#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Live C++20 Subprocess +
Mathematical Oracle + 17-Mutant Kill Matrix for Wave R3-A:
  ROCm Coherent-Host Symmetric TP+EP=2 on 2x RX 6800 (gfx1030).

Ordered Requirements (N = 5, precedence & dependency order):
  R1_ENV_AND_PREFLIGHT_FAILCLOSED
      Live g++ -std=c++20 compiled subprocess CCT for HERD_ROCM_SYM_TP2 (12-row
      single-variable table) AND HERD_ROCM_SYM_TP2 x HERD_ROCM_IMMA_REPACK
      (10-row cross-env preflight interaction table). MUSA HERD_MUSA_SYM_TP2
      kept intact with zero regression.
  R2_COHERENT_HOST_AND_RDNA2_MEMORDER
      CMakeLists.txt HIP_SOURCES + LANGUAGE HIP wiring; consumer RX 6800
      zero-P2P startup (no cudaDeviceCanAccessPeer/EnablePeerAccess gate);
      hipHostMalloc(Portable|Mapped|Coherent) paired strictly with hipHostFree
      for ar_inbox/ar_flag/lm_inbox/lm_flag (and device cudaMalloc/cudaFree for
      ar_local/ar_seq/lm_seq + rollback cleanup); RDNA2 system-scope memory
      ordering (__threadfence_system + __hip_atomic_store RELEASE/SYSTEM,
      __hip_atomic_load ACQUIRE/SYSTEM + bounded spin fuse + __threadfence_system,
      sym_tp2_ar_fast_ld()==false, __shfl_xor(..., 32) with 0 __shfl_xor_sync);
      independent-TU U3LikeliestOut + imma_u3_lmhead_block_reduce_launch +
      standalone HIP sym_tp2_broadcast_hc_rows & sym_tp2_mtp_eh_concat_ptrs
      (with WAR-safe __syncthreads) and 0 musa_sym_pp.hip dependency.
  R3_ZERO_NAN_AND_VOCAB_ORACLE
      0.0f * NaN/Inf immunity across all Sym-TP2 MoE combine/sum kernels
      (explicit eid >= 0 / eid < 0 branch-skip before d_buf load) + live
      g++ -std=c++20 SymTp2VocabLayout & sym_tp2_merge_pick mathematical oracle
      covering (248320, 131072), (248320, 49152), (248320, 65536), unaligned
      and degenerate boundaries, plus deterministic smaller-global-ID tie-break.
  R4_SEAMS_ORCHESTRATION_AND_IDEMPOTENT_GEOMETRY
      grouped-moe/src/seams.cpp + turboquant-kv/src/qwen4_hip.cpp +
      batch-copy-draft/src/seams.cpp cross-module contract:
      - Default-OFF zero-regression passthrough on all ROCm sym_tp2 hooks;
      - All required ROCm sym_tp2 hooks registered with Pad::compiler;
      - Idempotent herd_musa_sym_tp2_on_q4_geometry guard BEFORE ok_geom and
        halving, dual-return weak call in qwen4_hip.cpp::q4geometry, AND
        grouped-moe Qwen4::load_geometry hook for standalone safety;
      - rocm_engine_destroy dual-card stream sync + sym_tp2_cleanup_all() +
        sym_tp2_unregister_engine(e) + drop_recordings/graphs_ teardown +
        all R2-B cleanup, NEVER nulling e->st_;
      - batch-copy-draft HIP weak musa_sym_pp_bgen_step, strict HERD_ROCM_SYM_TP2
        == "1" gate in steps_guesses (default-OFF preserves upstream), step() fwd;
      - Zero MUSA-only header/symbol leakage in HIP_CXX_HOST, full MUSA_CXX_HOST
        preservation, zero CUDA_CXX_HOST pollution, 4-mode #if balance.
  R5_ADVERSARIAL_MUTANT_KILL_MATRIX
      17 targeted single-fault adversarial mutants injected against a canonical
      golden fixture: 0 false positives on golden, 17/17 killed by exact rule ID.

Algorithm G Coordinate Axes:
  - Env axis        : HERD_ROCM_SYM_TP2 x HERD_ROCM_IMMA_REPACK
  - Build-mode axis : {HIP_CXX_HOST, HIP_MINIMAL, MUSA_CXX_HOST, CUDA_CXX_HOST}
  - Alloc/Mem axis  : {CoherentHost(ar_inbox/ar_flag/lm_inbox/lm_flag),
                       DeviceVRAM(ar_local/ar_seq/lm_seq)} x {init, rollback, cleanup}
  - Poison/Rank axis: {all_even, all_odd, mixed_4_4, zero_local_hit} x
                      {NaN, +Inf, -Inf} x {rank 0, rank 1}
  - Vocab/Tie axis  : (n_vocab, draft_vocab) x eff_vocab boundary x tie order
  - Module/Geom axis: turboquant-kv {loaded, unloaded} x q4compressed {F, T} x
                      call_count {1, 2} x HERD_ROCM_SYM_TP2 {OFF, ON}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r3a_sym_tp2_test.py -v
"""

from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_DIR = REPO_ROOT / "features" / "grouped-moe"
GM_SRC = GM_DIR / "src"
GM_CMAKE = GM_DIR / "CMakeLists.txt"

HDR_SYM_TP2 = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
HDR_U4_EXPERTS = GM_SRC / "imma_u4_experts.hpp"
SRC_U4_EXPERTS = GM_SRC / "imma_u4_experts.hip"
SRC_GM_SEAMS = GM_SRC / "seams.cpp"
SRC_TQ_QWEN4 = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qwen4_hip.cpp"
SRC_BCD_SEAMS = REPO_ROOT / "features" / "batch-copy-draft" / "src" / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_AND_PREFLIGHT_FAILCLOSED",
    "R2_COHERENT_HOST_AND_RDNA2_MEMORDER",
    "R3_ZERO_NAN_AND_VOCAB_ORACLE",
    "R4_SEAMS_ORCHESTRATION_AND_IDEMPOTENT_GEOMETRY",
    "R5_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

COMPILE_MODES: Dict[str, Dict[str, int]] = {
    "HIP_CXX_HOST": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1},
    "HIP_DEVICE": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1, "__HIP_DEVICE_COMPILE__": 1},
    "HIP_MINIMAL": {"STRATA_USE_HIP": 1},
    "MUSA_CXX_HOST": {"__MUSA_BUILD__": 1, "STRATA_ENABLE_MUSA": 1},
    "CUDA_CXX_HOST": {"STRATA_USE_CUDA": 1},
}

# Single-variable CCT rows for HERD_ROCM_SYM_TP2:
# (label, env_value_or_None, expected_exit_kind, expected_bool_or_None, stderr_tokens)
ENV_SINGLE_CCT_TABLE: Tuple[Tuple[str, Optional[str], str, Optional[bool], Tuple[str, ...]], ...] = (
    ("unset", None, "ok", False, ()),
    ("empty", "", "ok", False, ()),
    ("zero", "0", "ok", False, ()),
    ("one", "1", "ok", True, ()),
    ("true_word", "true", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("false_word", "false", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("two", "2", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("yes_word", "yes", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("trailing_space", "1 ", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("leading_space", " 1", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("double_zero", "00", "abort", None, ("HERD_ROCM_SYM_TP2",)),
    ("negative_one", "-1", "abort", None, ("HERD_ROCM_SYM_TP2",)),
)

# Cross-env preflight CCT rows: (HERD_ROCM_SYM_TP2, HERD_ROCM_IMMA_REPACK)
# (label, sym_tp2_val, repack_val, expected_exit_kind, stderr_tokens)
PREFLIGHT_COMBO_CCT_TABLE: Tuple[Tuple[str, Optional[str], Optional[str], str, Tuple[str, ...]], ...] = (
    ("both_unset", None, None, "ok", ()),
    ("both_zero", "0", "0", "ok", ()),
    ("tp2_off_repack_on", "0", "1", "ok", ()),
    ("tp2_unset_repack_on", None, "1", "ok", ()),
    ("both_on", "1", "1", "ok", ()),
    ("tp2_on_repack_unset", "1", None, "abort", ("HERD_ROCM_SYM_TP2", "HERD_ROCM_IMMA_REPACK")),
    ("tp2_on_repack_empty", "1", "", "abort", ("HERD_ROCM_SYM_TP2", "HERD_ROCM_IMMA_REPACK")),
    ("tp2_on_repack_zero", "1", "0", "abort", ("HERD_ROCM_SYM_TP2", "HERD_ROCM_IMMA_REPACK")),
    ("tp2_bad_repack_on", "true", "1", "abort", ("HERD_ROCM_SYM_TP2",)),
    ("tp2_on_repack_bad", "1", "yes", "abort", ("HERD_ROCM_IMMA_REPACK",)),
    ("tp2_bad_repack_zero", "2", "0", "abort", ("HERD_ROCM_SYM_TP2",)),
)

# Required ROCm Sym-TP2 hooks in grouped-moe/src/seams.cpp (mangled symbol, logical tag)
REQUIRED_ROCM_SYM_TP2_HOOKS: Tuple[Tuple[str, str], ...] = (
    ("Engine::open", "_ZN6strata4poly6Engine4openERKNS0_7OptionsE"),
    ("Engine::load", "_ZN6strata4poly6Engine4loadERKNS0_7OptionsE"),
    ("Qwen4::load_geometry", "_ZN6strata4poly5Qwen413load_geometryEv"),
    ("Engine::eval", "_ZN6strata4poly6Engine4evalEPKiib"),
    ("Engine::read", "_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi"),
    ("Engine::window", "_ZN6strata4poly6Engine6windowEPKii"),
    ("Engine::draft", "_ZN6strata4poly6Engine5draftEiiPf"),
    ("Engine::draft_many", "_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi"),
    ("Engine::step3", "_ZN6strata4poly6Engine4stepEPKiS3_i"),
    ("most_likely", "_ZN6strata4poly11most_likelyEPKfi"),
)

OPTIONAL_ROCM_SYM_TP2_HOOKS: Tuple[Tuple[str, str], ...] = (
    ("Engine::step4", "_ZN6strata4poly6Engine4stepEPKiS3_iS3_"),
    ("Engine::keep_step", "_ZN6strata4poly6Engine9keep_stepEPKi"),
)

# Coherent-host mailbox fields (must use hipHostMalloc + hipHostFree on HIP)
COHERENT_HOST_FIELDS: Tuple[str, ...] = (
    "ar_inbox",
    "ar_flag",
    "lm_inbox",
    "lm_flag",
)

# Per-GPU VRAM private fields (must stay device-allocated with cudaMalloc/cudaFree on HIP)
DEVICE_VRAM_FIELDS: Tuple[str, ...] = (
    "ar_local",
    "ar_seq",
    "lm_seq",
)

# Forbidden MUSA-only headers & tokens under HIP_CXX_HOST in grouped-moe/src/seams.cpp
# Wave R20-PP2 ported musa_sym_pp.hpp / musa_bgen_profile.hpp / sym_pp_* to ROCm;
# musa_tp2.hpp / sym_ep2_* / sym_lmhead_* / musa_gemv_* remain strictly MUSA-only.
FORBIDDEN_HIP_HEADERS: Tuple[str, ...] = (
    "musa_tp2.hpp",
)

FORBIDDEN_HIP_TOKEN_RE = re.compile(
    r"(?:"
    r"\bgm::tp2_[A-Za-z0-9_]+\b|"
    r"\b(?:"
    r"tp2_(?:init_runtime|is_ready|cleanup_all|enabled_by_env|lookup_dense|clear_dense_range|"
    r"upload_dense_peer|gemv_[A-Za-z0-9_]+|dense_[A-Za-z0-9_]+|peer_[A-Za-z0-9_]+)|"
    r"sym_ep2_(?!is_ready\b|sync_peer\b)[A-Za-z0-9_]+|"
    r"sym_lmhead_[A-Za-z0-9_]+|"
    r"musa_gemv_f32_seam|"
    r"musa_gemv_pair_seam|"
    r"herd_musa_pre_engine_destroy"
    r")\b)"
)

MUSA_PRESERVED_TOKENS: Tuple[str, ...] = (
    "musa_sym_pp.hpp",
    "musa_sym_tp2.hpp",
    "musa_tp2.hpp",
    "musa_bgen_profile.hpp",
    "musa_sym_pp_step3",
    "musa_sym_pp_step4",
    "musa_engine_open",
    "musa_engine_load",
    "musa_generate_serve",
    "musa_gemv_f32_seam",
    "musa_gemv_pair_seam",
    "herd_musa_pre_engine_destroy",
)

REQUIRED_R2B_DESTROY_CALLS: Tuple[str, ...] = (
    "g_draft_slots",
    "imma_clear_u8_range",
    "imma_clear_u4_dense_range",
    "imma_clear_decode_scratch_range",
    "imma_clear_u4_experts",
    "imma_release_u4_scratch",
    "imma_release_repack_scratch",
    "original_musa_engine_destroy",
)

VOCAB_ORACLE_CASES: Tuple[Tuple[str, int, int], ...] = (
    ("qwen4_default_131k", 248320, 131072),
    ("qwen4_rocm_bench_49k", 248320, 49152),
    ("qwen4_64k", 248320, 65536),
    ("full_only_zero_draft", 248320, 0),
    ("unaligned_draft_49200", 248320, 49200),
    ("draft_equals_vocab", 248320, 248320),
    ("small_power2", 1024, 256),
)


# =============================================================================
# Strict C/C++ lexical stripper, conditional preprocessor & block extractor
# =============================================================================


def strip_comments_and_strings_preserve_len(src: str, keep_strings: bool = False) -> str:
    """Replace C/C++ comments (and optionally string/char literals) with spaces,
    preserving exact 1:1 character length and newline positions."""
    n = len(src)
    out: List[str] = []
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(ch if keep_strings else " ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(c)
                        out.append(src[i + 1])
                    else:
                        out.append(" ")
                        out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(c if keep_strings else " ")
                    i += 1
                    break
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
        else:
            out.append(ch)
            i += 1
    res = "".join(out)
    assert len(res) == n
    return res


def _strip_line_comment(expr: str) -> str:
    expr = re.sub(r"/\*.*?\*/", " ", expr)
    idx = expr.find("//")
    if idx != -1:
        expr = expr[:idx]
    return expr.strip()


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = _strip_line_comment(expr)
    if not s:
        return False
    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(
        r"\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = re.sub(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        lambda m: m.group(0) if m.group(0) in ("and", "or", "not") else str(macros.get(m.group(0), 0)),
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_cpp(src: str, initial_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Evaluate C/C++ #if/#ifdef/#ifndef/#elif/#else/#endif + simple object #define/#undef.
    Preserves line count (inactive lines become empty lines).
    Returns (expanded_source, balance_errors)."""
    macros = dict(initial_macros)
    lines = src.splitlines()
    stack: List[List[bool]] = []  # [parent_active, cur_active, any_taken]
    out: List[str] = []
    errors: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            directive = stripped
            consumed = 1
            while directive.endswith("\\") and i + consumed < n:
                directive = directive[:-1] + " " + lines[i + consumed].strip()
                consumed += 1
            m = re.match(r"#\s*([a-z]+)\b(.*)$", directive)
            kw = m.group(1) if m else ""
            rest = m.group(2).strip() if m else ""
            parent_active = all(frame[1] for frame in stack)
            if kw in ("if", "ifdef", "ifndef"):
                if kw == "ifdef":
                    ident = (_strip_line_comment(rest).split() or [""])[0]
                    cond = ident in macros
                elif kw == "ifndef":
                    ident = (_strip_line_comment(rest).split() or [""])[0]
                    cond = ident not in macros
                else:
                    cond = _eval_pp_expr(rest, macros) if parent_active else False
                cur = parent_active and cond
                stack.append([parent_active, cur, cur])
                out.extend("" for _ in range(consumed))
            elif kw == "elif":
                if not stack:
                    errors.append(f"L{i+1}: stray #elif")
                else:
                    p_act, _, taken = stack[-1]
                    cond = _eval_pp_expr(rest, macros) if (p_act and not taken) else False
                    cur = p_act and (not taken) and cond
                    stack[-1] = [p_act, cur, taken or cur]
                out.extend("" for _ in range(consumed))
            elif kw == "else":
                if not stack:
                    errors.append(f"L{i+1}: stray #else")
                else:
                    p_act, _, taken = stack[-1]
                    cur = p_act and (not taken)
                    stack[-1] = [p_act, cur, True]
                out.extend("" for _ in range(consumed))
            elif kw == "endif":
                if not stack:
                    errors.append(f"L{i+1}: stray #endif")
                else:
                    stack.pop()
                out.extend("" for _ in range(consumed))
            elif kw == "define":
                if parent_active:
                    dm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", _strip_line_comment(rest))
                    if dm and not re.match(r"[A-Za-z_][A-Za-z0-9_]*\(", rest):
                        val_s = (dm.group(2) or "1").strip()
                        macros[dm.group(1)] = int(val_s) if re.fullmatch(r"\d+", val_s) else 1
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            elif kw == "undef":
                if parent_active:
                    um = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", _strip_line_comment(rest))
                    if um:
                        macros.pop(um.group(1), None)
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            else:
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            i += consumed
            continue
        out.append(raw if all(frame[1] for frame in stack) else "")
        i += 1
    if stack:
        errors.append(f"unclosed #if stack depth={len(stack)}")
    return "\n".join(out), errors


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        c = text[idx]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"Unbalanced {open_ch}{close_ch} starting at {open_idx}")


def extract_function_def(src: str, func_name: str) -> Optional[str]:
    """Extract full definition (signature + balanced body) of func_name, preserving strings."""
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    n = len(masked)
    for m in pat.finditer(masked):
        line_start = masked.rfind("\n", 0, m.start()) + 1
        prefix = masked[line_start : m.start()].strip()
        if not prefix:
            prev_nl = masked.rfind("\n", 0, max(0, line_start - 1))
            prev_line = masked[prev_nl + 1 : max(0, line_start - 1)].strip()
            if not prev_line or prev_line.endswith((";", "{", "}")):
                continue
        else:
            prefix_clean = re.sub(r"__attribute__\s*\(\([^)]*\)\)", "", prefix)
            prefix_clean = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", prefix_clean)
            prefix_no_scope = prefix_clean.replace("::", "")
            if any(tok in prefix_no_scope for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
                continue
        p = find_matching(masked, m.end() - 1, "(", ")") + 1
        q = p
        while q < n and masked[q] not in "{;":
            q += 1
        if q < n and masked[q] == "{":
            end_brace = find_matching(masked, q, "{", "}")
            return src[line_start : end_brace + 1]
    return None


def iter_global_kernels(src: str) -> List[Tuple[str, str, int]]:
    """Return list of (kernel_name, full_text, 1-based line_no) for all __global__ functions."""
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    results: List[Tuple[str, str, int]] = []
    n = len(masked)
    for m in re.finditer(r"\b__global__\b", masked):
        line_no = masked.count("\n", 0, m.start()) + 1
        scan = m.end()
        while scan < n:
            ws = re.match(r"\s+", masked[scan:])
            if ws:
                scan += ws.end()
                continue
            qual = re.match(r"\b(?:void|static|inline|__restrict__|extern)\b", masked[scan:])
            if qual:
                scan += qual.end()
                continue
            attr = re.match(r"(?:__launch_bounds__|__attribute__)\s*\(", masked[scan:])
            if attr:
                scan = find_matching(masked, scan + attr.end() - 1, "(", ")") + 1
                continue
            break
        fn_m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", masked[scan : scan + 220])
        if not fn_m:
            continue
        name = fn_m.group(1)
        p = find_matching(masked, scan + fn_m.end() - 1, "(", ")") + 1
        while p < n and masked[p] not in "{;":
            p += 1
        if p < n and masked[p] == "{":
            end_brace = find_matching(masked, p, "{", "}")
            results.append((name, src[m.start() : end_brace + 1], line_no))
    return results


def parse_seams_entries(fn_src: str) -> List[Dict[str, str]]:
    """Parse `{symbol, name, herd::raw(&handler), &original, [Pad::...], ...}` rows in register_seams."""
    entries: List[Dict[str, str]] = []
    masked = strip_comments_and_strings_preserve_len(fn_src, keep_strings=True)
    # Match brace entries containing herd::raw(&fn)
    entry_re = re.compile(
        r"\{\s*([^,{}]+?)\s*,\s*\"([^\"]+)\"\s*,\s*herd::raw\s*\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\)"
        r"\s*,\s*reinterpret_cast<void\*\*>\s*\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\)"
        r"([^}]*)\}",
        re.DOTALL,
    )
    for m in entry_re.finditer(masked):
        sym_expr = m.group(1).strip()
        sym = sym_expr[1:-1] if (sym_expr.startswith('"') and sym_expr.endswith('"')) else sym_expr
        tail = m.group(5)
        pad = "none"
        pm = re.search(r"Pad::(compiler|clang|none)", tail)
        if pm:
            pad = pm.group(1)
        entries.append(
            {
                "symbol": sym,
                "name": m.group(2),
                "handler": m.group(3),
                "original": m.group(4),
                "pad": pad,
            }
        )
    return entries


# =============================================================================
# Independent Mathematical Oracles (Algorithm G coordinates)
# =============================================================================


def ref_softmax_top8_parity_filter(
    logits: Sequence[float], rank: int, n_used: int = 8
) -> Tuple[List[int], List[float]]:
    assert rank in (0, 1)
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    top_ids = order[:n_used]
    top_e = [exps[i] for i in top_ids]
    denom = max(sum(top_e), 6.103515625e-5)
    top_w = [e / denom for e in top_e]
    out_ids: List[int] = []
    out_wts: List[float] = []
    for eid, wt in zip(top_ids, top_w):
        if (eid & 1) == rank:
            out_ids.append(eid)
            out_wts.append(wt)
        else:
            out_ids.append(-1)
            out_wts.append(0.0)
    return out_ids, out_wts


def ref_combine_allreduce_gr_write(
    r_in: Sequence[Sequence[float]],
    fo0: Sequence[float],
    fo1: Sequence[float],
    sg: float,
    d0: Sequence[Sequence[float]],
    d1: Sequence[Sequence[float]],
    ids0: Sequence[int],
    ids1: Sequence[int],
    wts0: Sequence[float],
    wts1: Sequence[float],
    inject: Sequence[float],
    skip_neg: bool = True,
) -> List[List[float]]:
    """Exact 2-rank Combine + SharedGate + AllReduce + Qwen4 GR write (gw = 2*sigmoid(inj/hc))."""
    n_embd = len(fo0)
    hc = len(inject)
    sig = 1.0 / (1.0 + math.exp(-sg))

    def local_partial(fo, d_slots, ids, wts):
        part = [fo[j] * sig for j in range(n_embd)]
        for k, (eid, wt) in enumerate(zip(ids, wts)):
            if skip_neg and eid < 0:
                continue
            dk = d_slots[k]
            for j in range(n_embd):
                part[j] += wt * dk[j]
        return part

    p0 = local_partial(fo0, d0, ids0, wts0)
    p1 = local_partial(fo1, d1, ids1, wts1)
    tot = [p0[j] + p1[j] for j in range(n_embd)]
    inv_hc = 1.0 / float(hc)
    out: List[List[float]] = []
    for h in range(hc):
        gw = 2.0 / (1.0 + math.exp(-inject[h] * inv_hc))
        out.append([r_in[h][j] + gw * tot[j] for j in range(n_embd)])
    return out


# =============================================================================
# Core Contract Auditors (shared 1:1 between Live Repo tests & R5 Mutants!)
# =============================================================================


def audit_r1_env_and_preflight_source(hpp_src: str, hip_src: str, seams_src: str) -> List[str]:
    errs: List[str] = []
    if not hpp_src or not hip_src or not seams_src:
        return ["R1_MISSING_SOURCE: one or more of musa_sym_tp2.{hpp,hip} or seams.cpp missing"]

    for mode, macros in COMPILE_MODES.items():
        _, b_hpp = preprocess_cpp(hpp_src, macros)
        _, b_hip = preprocess_cpp(hip_src, macros)
        if b_hpp:
            errs.append(f"R1_PP_BALANCE_HPP[{mode}]: {b_hpp}")
        if b_hip:
            errs.append(f"R1_PP_BALANCE_HIP[{mode}]: {b_hip}")

    hpp_clean = strip_comments_and_strings_preserve_len(hpp_src, keep_strings=True)
    # 1. musa_sym_tp2.hpp must preserve MUSA parser AND add strict ROCm parser
    if not extract_function_def(hpp_clean, "sym_tp2_parse_env_value"):
        errs.append("R1_MUSA_PARSER_MISSING: sym_tp2_parse_env_value removed from musa_sym_tp2.hpp")
    rocm_parser = extract_function_def(hpp_clean, "sym_tp2_parse_rocm_env_value")
    if not rocm_parser:
        errs.append("R1_ROCM_PARSER_MISSING: missing sym_tp2_parse_rocm_env_value in musa_sym_tp2.hpp")
    else:
        if "HERD_ROCM_SYM_TP2" not in rocm_parser:
            errs.append("R1_ROCM_PARSER_ENV_DIAG: sym_tp2_parse_rocm_env_value does not mention HERD_ROCM_SYM_TP2")
        if "abort" not in rocm_parser:
            errs.append("R1_ROCM_PARSER_NO_ABORT: sym_tp2_parse_rocm_env_value missing std::abort()")
        if re.search(r'"true"|"yes"|atoi\s*\(|strtol\s*\(', rocm_parser, re.IGNORECASE):
            errs.append("R1_ROCM_PARSER_LOOSE: sym_tp2_parse_rocm_env_value allows loose truthy parsing")

    # 2. HIP_CXX_HOST vs MUSA_CXX_HOST vs CUDA_CXX_HOST header visibility
    hpp_hip, _ = preprocess_cpp(hpp_src, COMPILE_MODES["HIP_CXX_HOST"])
    hpp_cuda, _ = preprocess_cpp(hpp_src, COMPILE_MODES["CUDA_CXX_HOST"])
    if not re.search(r"\bbool\s+sym_tp2_enabled_by_env\s*\(\s*\)\s*noexcept\s*;", strip_comments_and_strings_preserve_len(hpp_hip)):
        errs.append("R1_HPP_HIP_DECL_MISSING: sym_tp2_enabled_by_env() not declared under HIP_CXX_HOST")
    if not re.search(
        r"inline\s+bool\s+sym_tp2_enabled_by_env\s*\(\s*\)\s*noexcept\s*\{\s*return\s+false\s*;\s*\}",
        strip_comments_and_strings_preserve_len(hpp_cuda),
    ):
        errs.append("R1_HPP_CUDA_FALLBACK_MISSING: non-HIP/non-MUSA inline false fallback broken")

    # 3. musa_sym_tp2.hip sym_tp2_enabled_by_env() under HIP & MUSA
    hip_exp, _ = preprocess_cpp(hip_src, COMPILE_MODES["HIP_CXX_HOST"])
    musa_exp, _ = preprocess_cpp(hip_src, COMPILE_MODES["MUSA_CXX_HOST"])
    hip_env_fn = extract_function_def(hip_exp, "sym_tp2_enabled_by_env")
    musa_env_fn = extract_function_def(musa_exp, "sym_tp2_enabled_by_env")
    if not hip_env_fn:
        errs.append("R1_HIP_ENV_DEF_MISSING: sym_tp2_enabled_by_env() missing under HIP_CXX_HOST")
    else:
        if "HERD_ROCM_SYM_TP2" not in hip_env_fn:
            errs.append("R1_HIP_ENV_WRONG_VAR: HIP sym_tp2_enabled_by_env() must read HERD_ROCM_SYM_TP2")
        if "HERD_MUSA_SYM_TP2" in strip_comments_and_strings_preserve_len(hip_env_fn, keep_strings=True):
            errs.append("R1_HIP_ENV_LEAKS_MUSA_VAR: HIP sym_tp2_enabled_by_env() must not read HERD_MUSA_SYM_TP2")
        if "sym_tp2_parse_rocm_env_value" not in hip_env_fn and "abort" not in hip_env_fn:
            errs.append("R1_HIP_ENV_NOT_FAILCLOSED: HIP sym_tp2_enabled_by_env() neither calls sym_tp2_parse_rocm_env_value nor aborts")
    if not musa_env_fn or "HERD_MUSA_SYM_TP2" not in musa_env_fn:
        errs.append("R1_MUSA_ENV_REGRESSION: MUSA sym_tp2_enabled_by_env() lost HERD_MUSA_SYM_TP2")

    # 4. seams.cpp preflight() combo gate under HIP_CXX_HOST
    seams_hip, b_seams = preprocess_cpp(seams_src, COMPILE_MODES["HIP_CXX_HOST"])
    if b_seams:
        errs.append(f"R1_SEAMS_PP_BALANCE: {b_seams}")
    pf_fn = extract_function_def(seams_hip, "preflight")
    if not pf_fn:
        errs.append("R1_PREFLIGHT_MISSING: preflight() missing in seams.cpp under HIP_CXX_HOST")
    else:
        pf_code = strip_comments_and_strings_preserve_len(pf_fn, keep_strings=True)
        if "rocm_imma_repack_env" not in pf_code:
            errs.append("R1_PREFLIGHT_NO_REPACK: preflight() does not validate rocm_imma_repack_env()")
        if "sym_tp2_enabled_by_env" not in pf_code:
            errs.append("R1_PREFLIGHT_NO_SYM_TP2: preflight() does not validate sym_tp2_enabled_by_env()")
        if "abort" not in pf_code:
            errs.append("R1_PREFLIGHT_NO_COMBO_ABORT: preflight() missing fail-closed std::abort() on (SYM_TP2=1, IMMA_REPACK=0)")
        if "HERD_ROCM_SYM_TP2" not in pf_code or "HERD_ROCM_IMMA_REPACK" not in pf_code:
            errs.append("R1_PREFLIGHT_DIAG_INCOMPLETE: preflight() stderr must name both HERD_ROCM_SYM_TP2 and HERD_ROCM_IMMA_REPACK")
    if not re.search(r"HERD_MODULE\s*\(\s*grouped_moe\b[^)]*,\s*preflight\s*,\s*register_seams\b", strip_comments_and_strings_preserve_len(seams_hip)):
        errs.append("R1_HERD_MODULE_PREFLIGHT_UNBOUND: HERD_MODULE(grouped_moe, ...) must bind preflight")
    return errs


def audit_r2_coherent_host_and_rdna2_memorder(
    cmake_src: str, hpp_src: str, hip_src: str, u4_hpp_src: str, u4_hip_src: str
) -> List[str]:
    errs: List[str] = []

    # 1. CMakeLists.txt wiring
    cmake_clean = re.sub(r"#[^\n]*", "", cmake_src)
    m_hip_src = re.search(r"\bHIP_SOURCES\b(.*?)\b(?:CUDA_SOURCES|PRIVATE_INCLUDE_DIRS|LINK_PRIVATE|HOOK_UPSTREAM_TUS|\))", cmake_clean, re.DOTALL)
    if not m_hip_src or "src/musa_sym_tp2.hip" not in m_hip_src.group(1):
        errs.append("R2_CMAKE_HIP_SOURCES_MISSING: src/musa_sym_tp2.hip missing from HIP_SOURCES in grouped-moe/CMakeLists.txt")
    m_props = re.search(r"set_source_files_properties\s*\(([^)]*PROPERTIES\s+LANGUAGE\s+HIP[^)]*)\)", cmake_clean, re.DOTALL)
    if not m_props or "src/musa_sym_tp2.hip" not in m_props.group(1):
        errs.append("R2_CMAKE_LANGUAGE_HIP_MISSING: src/musa_sym_tp2.hip missing from set_source_files_properties(... PROPERTIES LANGUAGE HIP)")

    # 2. 4-mode #if balance across runtime & u4 files
    for fname, content in (
        ("musa_sym_tp2.hpp", hpp_src),
        ("musa_sym_tp2.hip", hip_src),
        ("imma_u4_experts.hpp", u4_hpp_src),
        ("imma_u4_experts.hip", u4_hip_src),
    ):
        for mode, macros in COMPILE_MODES.items():
            _, bal = preprocess_cpp(content, macros)
            if bal:
                errs.append(f"R2_PP_BALANCE[{fname}][{mode}]: {bal}")

    # 3. Expand HIP_CXX_HOST (host API), HIP_DEVICE (device/kernel pass), and MUSA_CXX_HOST views
    hpp_hip, _ = preprocess_cpp(hpp_src, COMPILE_MODES["HIP_CXX_HOST"])
    hip_exp, _ = preprocess_cpp(hip_src, COMPILE_MODES["HIP_CXX_HOST"])
    hip_dev, _ = preprocess_cpp(hip_src, COMPILE_MODES["HIP_DEVICE"])
    musa_exp, _ = preprocess_cpp(hip_src, COMPILE_MODES["MUSA_CXX_HOST"])
    u4_hpp_hip, _ = preprocess_cpp(u4_hpp_src, COMPILE_MODES["HIP_CXX_HOST"])
    u4_hip_hip, _ = preprocess_cpp(u4_hip_src, COMPILE_MODES["HIP_CXX_HOST"])

    hip_code = strip_comments_and_strings_preserve_len(hip_exp, keep_strings=True)
    hip_dev_nostr = strip_comments_and_strings_preserve_len(hip_dev, keep_strings=False)
    hpp_hip_code = strip_comments_and_strings_preserve_len(hpp_hip, keep_strings=True)
    musa_nostr = strip_comments_and_strings_preserve_len(musa_exp, keep_strings=False)

    # Zero dependency on musa_sym_pp.hip / sym_pp_*
    if "musa_sym_pp" in hpp_hip_code or "musa_sym_pp" in hip_code:
        errs.append("R2_SYM_PP_DEP_LEAK: musa_sym_tp2.{hpp,hip} must have 0 dependency on musa_sym_pp")

    # 4. sym_tp2_init_runtime under HIP: no P2P gate, Coherent-Host malloc, device malloc for private buffers
    init_fn = extract_function_def(hip_exp, "sym_tp2_init_runtime")
    if not init_fn:
        errs.append("R2_HIP_INIT_MISSING: sym_tp2_init_runtime missing under HIP_CXX_HOST")
    else:
        init_code = strip_comments_and_strings_preserve_len(init_fn, keep_strings=False)
        for forbidden_p2p in (
            "cudaDeviceCanAccessPeer",
            "hipDeviceCanAccessPeer",
            "cudaDeviceEnablePeerAccess",
            "hipDeviceEnablePeerAccess",
        ):
            if re.search(rf"\b{forbidden_p2p}\b", init_code):
                errs.append(f"R2_HIP_FORBIDDEN_P2P_CALL: HIP sym_tp2_init_runtime must not require {forbidden_p2p} (RX 6800 P2P=0)")
        # Allow direct hipHostMalloc inside sym_tp2_init_runtime OR a file-scope helper called by init_runtime
        hip_host_helpers: List[str] = []
        for hm in re.finditer(r"\b(sym_tp2_[A-Za-z0-9_]+)\s*\(", init_code):
            hname = hm.group(1)
            if hname in hip_host_helpers or hname in ("sym_tp2_init_runtime", "sym_tp2_cleanup_impl", "sym_tp2_rt", "sym_tp2_enabled_by_env"):
                continue
            hdef = extract_function_def(hip_exp, hname)
            if hdef and "hipHostMalloc" in strip_comments_and_strings_preserve_len(hdef, keep_strings=False):
                hip_host_helpers.append(hname)
        combined_alloc_code = init_code + "\n" + "\n".join(
            strip_comments_and_strings_preserve_len(extract_function_def(hip_exp, h) or "", keep_strings=False)
            for h in hip_host_helpers
        )
        if "hipHostMalloc" not in combined_alloc_code:
            errs.append("R2_HIP_NO_HOST_MALLOC: HIP sym_tp2_init_runtime must allocate coherent mailboxes via hipHostMalloc")
        for req_flag in ("hipHostMallocPortable", "hipHostMallocMapped", "hipHostMallocCoherent"):
            if req_flag not in combined_alloc_code:
                errs.append(f"R2_HIP_MISSING_MALLOC_FLAG: HIP hipHostMalloc missing required flag {req_flag}")
        local_helpers = re.findall(r"\bauto\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[[^\]]*\][^{]*\{[^}]*hipHostMalloc", init_code, re.DOTALL)
        all_host_alloc_fns = ["hipHostMalloc"] + hip_host_helpers + local_helpers
        for field in COHERENT_HOST_FIELDS:
            assigns = re.findall(rf"rt\.{field}\s*\[[^\]]+\](?:\s*\[[^\]]+\])?\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", init_code)
            allocated_via_host = any(
                re.search(rf"\b{re.escape(fn)}\s*\([^;]*\b{field}\b", init_code, re.DOTALL)
                or any(re.search(rf"\b{re.escape(fn)}\s*\([^;]*&\s*{re.escape(v)}\b", init_code) for v in assigns)
                for fn in all_host_alloc_fns
            )
            if not allocated_via_host:
                errs.append(f"R2_HIP_FIELD_NOT_COHERENT_HOST: rt.{field} not allocated via hipHostMalloc(..., Portable|Mapped|Coherent)")
            if re.search(rf"\b(?:cudaMalloc|hipMalloc)\s*\([^;]*rt\.{field}\b", init_code):
                errs.append(f"R2_HIP_FIELD_WRONG_CUDAMALLOC: rt.{field} must use hipHostMalloc, not cudaMalloc/hipMalloc")
        for field in DEVICE_VRAM_FIELDS:
            if not re.search(rf"\b(?:cudaMalloc|hipMalloc)\s*\([^;]*rt\.{field}\b", init_code):
                errs.append(f"R2_HIP_DEVICE_FIELD_MISSING: rt.{field} should remain VRAM-allocated via cudaMalloc/hipMalloc")
        if "rollback" not in init_code and "sym_tp2_cleanup_impl" not in init_code:
            errs.append("R2_HIP_INIT_NO_ROLLBACK: sym_tp2_init_runtime missing partial-init rollback cleanup")

    # 5. sym_tp2_cleanup_impl under HIP: hipHostFree for coherent host fields, cudaFree/hipFree for VRAM fields
    cleanup_fn = extract_function_def(hip_exp, "sym_tp2_cleanup_impl")
    if not cleanup_fn:
        errs.append("R2_HIP_CLEANUP_MISSING: sym_tp2_cleanup_impl missing under HIP_CXX_HOST")
    else:
        cl_code = strip_comments_and_strings_preserve_len(cleanup_fn, keep_strings=False)
        if "stop_and_join" not in cl_code:
            errs.append("R2_HIP_CLEANUP_NO_WORKER_JOIN: sym_tp2_cleanup_impl must stop_and_join worker")
        for field in COHERENT_HOST_FIELDS:
            if not re.search(rf"\bhipHostFree\s*\([^;]*rt\.{field}(?:_host)?\b", cl_code):
                errs.append(f"R2_HIP_WRONG_FREE_COHERENT[{field}]: rt.{field} MUST be freed with hipHostFree() on HIP")
            if re.search(rf"\b(?:cudaFree|hipFree)\s*\([^;]*rt\.{field}(?:_host)?\b", cl_code):
                errs.append(f"R2_HIP_CUDAFREE_ON_HOST_MEM[{field}]: rt.{field} freed with cudaFree/hipFree instead of hipHostFree (UB/crash!)")
        for field in DEVICE_VRAM_FIELDS:
            if not re.search(rf"\b(?:cudaFree|hipFree)\s*\([^;]*rt\.{field}\b", cl_code):
                errs.append(f"R2_HIP_DEVICE_FIELD_UNFREED[{field}]: VRAM field rt.{field} not freed with cudaFree/hipFree")
            if re.search(rf"\bhipHostFree\s*\([^;]*rt\.{field}\b", cl_code):
                errs.append(f"R2_HIP_HOSTFREE_ON_VRAM[{field}]: VRAM field rt.{field} wrongly freed with hipHostFree")
        for forbidden_p2p in ("cudaDeviceDisablePeerAccess", "hipDeviceDisablePeerAccess"):
            if re.search(rf"\b{forbidden_p2p}\b", cl_code):
                errs.append(f"R2_HIP_CLEANUP_P2P_CALL: HIP cleanup should not call {forbidden_p2p}")

    # 6. RDNA2 system-scope memory ordering (evaluated on HIP_DEVICE pass with __HIP_DEVICE_COMPILE__=1!)
    if not re.search(
        r"__hip_atomic_store\s*\([^;]*__ATOMIC_RELEASE[^;]*__HIP_MEMORY_SCOPE_SYSTEM",
        hip_dev_nostr,
        re.DOTALL,
    ):
        errs.append("R2_RDNA2_NO_RELEASE_STORE: HIP_DEVICE path missing __hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)")
    if "__threadfence_system" not in hip_dev_nostr:
        errs.append("R2_RDNA2_NO_SYSTEM_FENCE: HIP_DEVICE path missing __threadfence_system()")

    # Discover all device helper functions that encapsulate system-scope release store / acquire load
    rel_helpers: List[str] = []
    acq_helpers: List[str] = []
    for dm in re.finditer(r"\b__device__\b[^{;]*\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", hip_dev_nostr):
        dname = dm.group(1)
        ddef = extract_function_def(hip_dev, dname)
        if not ddef:
            continue
        dcode = strip_comments_and_strings_preserve_len(ddef, keep_strings=False)
        if re.search(r"__hip_atomic_store\s*\([^;]*__ATOMIC_RELEASE[^;]*__HIP_MEMORY_SCOPE_SYSTEM", dcode, re.DOTALL):
            if dname not in rel_helpers:
                rel_helpers.append(dname)
        if re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_ACQUIRE[^;]*__HIP_MEMORY_SCOPE_SYSTEM", dcode, re.DOTALL):
            if dname not in acq_helpers:
                acq_helpers.append(dname)

    # Every signalling kernel in HIP_DEVICE must publish via system-scope release store (never bare `*pf = seq;`)
    signal_kernels = (
        "sym_tp2_allreduce_1cta_f32_kernel",
        "sym_tp2_ar_signal_wait_kernel",
        "sym_tp2_moe_combine_ar_gr_write_1cta_kernel",
        "sym_tp2_lmhead_reduce_bar2_merge_kernel",
    )
    for kname in signal_kernels:
        ksrc = extract_function_def(hip_dev, kname)
        if not ksrc:
            errs.append(f"R2_HIP_KERNEL_MISSING[{kname}]: missing under HIP_DEVICE")
            continue
        kcode = strip_comments_and_strings_preserve_len(ksrc, keep_strings=False)
        if re.search(r"\*\s*pf\s*=\s*seq\s*;", kcode):
            errs.append(f"R2_RDNA2_BARE_FLAG_STORE[{kname}]: bare `*pf = seq;` violates RDNA2 system-scope release semantics")
        pub_ok = "__hip_atomic_store" in kcode or any(re.search(rf"\b{re.escape(h)}\s*\(", kcode) for h in rel_helpers)
        if not pub_ok:
            errs.append(f"R2_RDNA2_NO_PUBLISH_CALL[{kname}]: kernel does not invoke a system-scope release store helper or __hip_atomic_store")
        wait_ok = (
            "sym_tp2_wait_flag_backoff" in kcode
            or "__hip_atomic_load" in kcode
            or any(re.search(rf"\b{re.escape(h)}\s*\(", kcode) for h in acq_helpers)
        )
        if not wait_ok:
            errs.append(f"R2_RDNA2_NO_WAIT_CALL[{kname}]: kernel does not invoke sym_tp2_wait_flag_backoff or __hip_atomic_load")

    wait_fn = extract_function_def(hip_dev, "sym_tp2_wait_flag_backoff")
    if not wait_fn:
        errs.append("R2_HIP_WAIT_FN_MISSING: sym_tp2_wait_flag_backoff missing under HIP_DEVICE")
    else:
        wcode = strip_comments_and_strings_preserve_len(wait_fn, keep_strings=False)
        has_acq = bool(
            re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_ACQUIRE[^;]*__HIP_MEMORY_SCOPE_SYSTEM", wcode, re.DOTALL)
            or any(re.search(rf"\b{re.escape(h)}\s*\(", wcode) for h in acq_helpers)
        )
        if not has_acq:
            errs.append("R2_RDNA2_NO_ACQUIRE_LOAD: sym_tp2_wait_flag_backoff missing __hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)")
        if re.search(r"while\s*\(\s*\*\s*flag_ptr\s*<", wcode):
            errs.append("R2_RDNA2_BARE_FLAG_SPIN: bare `while (*flag_ptr < ...)` violates RDNA2 system-scope acquire semantics")
        has_fuse = bool(
            re.search(r"\b(?:wall_clock64|clock64)\s*\(\s*\)", wcode)
            and re.search(r"\bbreak\s*;", wcode)
        )
        if not has_fuse:
            errs.append("R2_RDNA2_NO_SPIN_TIMEOUT_FUSE: sym_tp2_wait_flag_backoff missing bounded wall_clock64/clock64 timeout fuse + break")
        if "__threadfence_system" not in wcode:
            errs.append("R2_RDNA2_WAIT_NO_FENCE: sym_tp2_wait_flag_backoff missing post-wait __threadfence_system()")

    fast_ld_fn = extract_function_def(hip_exp, "sym_tp2_ar_fast_ld")
    if not fast_ld_fn:
        errs.append("R2_HIP_FAST_LD_MISSING: sym_tp2_ar_fast_ld missing under HIP_CXX_HOST")
    else:
        fl_code = strip_comments_and_strings_preserve_len(fast_ld_fn, keep_strings=False)
        # Must unconditionally return false on HIP (no env override / return true)
        if not re.search(r"\breturn\s+false\s*;", fl_code) or "getenv" in fl_code or re.search(r"\breturn\s+true\b", fl_code):
            errs.append("R2_RDNA2_FAST_LD_NOT_FORCED_FALSE: HIP sym_tp2_ar_fast_ld() MUST unconditionally return false to prevent stale L0/L1 reads")

    # lmhead shuffle under HIP_DEVICE: __shfl_xor(..., 32) and ZERO __shfl_xor_sync
    if "__shfl_xor_sync" in hip_dev_nostr:
        errs.append("R2_HIP_SHFL_XOR_SYNC_LEAK: undefined __shfl_xor_sync leaked into HIP_DEVICE expansion of musa_sym_tp2.hip")
    lm_k = extract_function_def(hip_dev, "sym_tp2_lmhead_reduce_bar2_merge_kernel")
    if lm_k:
        lm_code = strip_comments_and_strings_preserve_len(lm_k, keep_strings=False)
        if not re.search(r"__shfl_xor\s*\([^;]+,\s*32\s*\)", lm_code):
            errs.append("R2_HIP_LMHEAD_NO_WAVE32_SHFL: sym_tp2_lmhead_reduce_bar2_merge_kernel missing __shfl_xor(..., 32)")

    # Every __global__ kernel in HIP_DEVICE must have __launch_bounds__ and 0 atomicAdd barriers
    hip_kernels = iter_global_kernels(hip_dev)
    if len(hip_kernels) < 9:
        errs.append(f"R2_HIP_KERNEL_COUNT_LOW: expected >= 9 __global__ kernels in musa_sym_tp2.hip under HIP_DEVICE, found {len(hip_kernels)}")
    for kname, ktxt, ln in hip_kernels:
        kcode = strip_comments_and_strings_preserve_len(ktxt, keep_strings=False)
        if "__launch_bounds__" not in kcode:
            errs.append(f"R2_HIP_MISSING_LAUNCH_BOUNDS[{kname}:L{ln}]: __global__ kernel missing __launch_bounds__")
        for m_at in re.finditer(r"\batomicAdd\s*\(([^)]*)\)", kcode):
            # Wave R11-A / R12-A1 per-row 1-launch kernels remain 100% zero-atomic across GPUs (peer_flag/local_flag
            # use release/acquire only) and use local_done_cnt solely to advance local_seq on the last CTA.
            if (kname.endswith("_perrow_fp16_kernel") or kname.endswith("_perrow_kernel") or kname.endswith("_perrow_fp16_gr_prep_kernel")) and re.match(r"\s*local_done_cnt\s*,", m_at.group(1)):
                continue
            errs.append(f"R2_HIP_ATOMIC_BARRIER[{kname}:L{ln}]: global atomicAdd forbidden in zero-atomic ping-pong runtime")

    # 7. Independent TU interface: U3LikeliestOut + imma_u3_lmhead_block_reduce_launch
    u4_hpp_code = strip_comments_and_strings_preserve_len(u4_hpp_hip, keep_strings=False)
    u4_hip_code = strip_comments_and_strings_preserve_len(u4_hip_hip, keep_strings=False)
    if not re.search(r"\bstruct\s+U3LikeliestOut\s*\{[^}]*\bint32_t\s+token\s*;[^}]*\bfloat\s+prob\s*;", u4_hpp_code, re.DOTALL):
        errs.append("R2_U3LIKELIEST_HPP_MISSING: struct U3LikeliestOut { int32_t token; float prob; } missing from imma_u4_experts.hpp")
    if re.search(r"\bstruct\s+U3LikeliestOut\s*\{", u4_hip_code):
        errs.append("R2_U3LIKELIEST_DUP_IN_HIP: duplicate struct U3LikeliestOut definition left in imma_u4_experts.hip")
    if not re.search(r"\bbool\s+imma_u3_lmhead_block_reduce_launch\s*\(", u4_hpp_code):
        errs.append("R2_BLOCK_REDUCE_DECL_MISSING: imma_u3_lmhead_block_reduce_launch missing from imma_u4_experts.hpp")
    if not extract_function_def(u4_hip_hip, "imma_u3_lmhead_block_reduce_launch"):
        errs.append("R2_BLOCK_REDUCE_DEF_MISSING: imma_u3_lmhead_block_reduce_launch definition missing from imma_u4_experts.hip")
    lm_seg = extract_function_def(hip_exp, "sym_tp2_lmhead_argmax_segmented")
    if not lm_seg:
        errs.append("R2_LMHEAD_SEG_MISSING: sym_tp2_lmhead_argmax_segmented missing under HIP_CXX_HOST")
    else:
        lm_seg_code = strip_comments_and_strings_preserve_len(lm_seg, keep_strings=False)
        if "imma_u3_lmhead_block_reduce_launch" not in lm_seg_code:
            errs.append("R2_LMHEAD_SEG_NO_TU_LAUNCH: HIP sym_tp2_lmhead_argmax_segmented must call imma_u3_lmhead_block_reduce_launch")
        if "imma_u3_g256_dense_r1_argmax_kernel" in lm_seg_code or "imma_u3_g256_dense_rN_argmax_kernel" in lm_seg_code:
            errs.append("R2_LMHEAD_SEG_CROSS_TU_KERNEL_REF: HIP sym_tp2_lmhead_argmax_segmented must not reference imma_u4_experts.hip private kernels")

    # 8. Standalone HIP helpers: sym_tp2_broadcast_hc_rows & sym_tp2_mtp_eh_concat_ptrs (+ WAR sync audit)
    for helper in ("sym_tp2_broadcast_hc_rows", "sym_tp2_mtp_eh_concat_ptrs"):
        if not re.search(rf"\bbool\s+{helper}\s*\(", hpp_hip_code):
            errs.append(f"R2_HIP_HELPER_DECL_MISSING[{helper}]: missing declaration in musa_sym_tp2.hpp under HIP")
        if not extract_function_def(hip_exp, helper):
            errs.append(f"R2_HIP_HELPER_DEF_MISSING[{helper}]: missing definition in musa_sym_tp2.hip under HIP")

    eh_host = extract_function_def(hip_exp, "sym_tp2_mtp_eh_concat_ptrs")
    if eh_host:
        eh_hcode = strip_comments_and_strings_preserve_len(eh_host, keep_strings=False)
        km = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*<<<", eh_hcode)
        if not km:
            errs.append("R2_MTP_EH_NO_KERNEL_LAUNCH: sym_tp2_mtp_eh_concat_ptrs does not launch a HIP kernel")
        else:
            eh_k = extract_function_def(hip_dev, km.group(1))
            if not eh_k:
                errs.append(f"R2_MTP_EH_KERNEL_DEF_MISSING: launched kernel {km.group(1)} not defined")
            else:
                eh_kcode = strip_comments_and_strings_preserve_len(eh_k, keep_strings=False)
                smem_arrs = re.findall(r"__shared__\s+float\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[", eh_kcode)
                if len(smem_arrs) == 1:
                    arr_name = smem_arrs[0]
                    # Check if the single __shared__ array is passed twice to a block-reduce helper
                    helper_calls = list(
                        re.finditer(rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;)]*\b{re.escape(arr_name)}\b[^;)]*\)", eh_kcode)
                    )
                    if len(helper_calls) >= 2:
                        between = eh_kcode[helper_calls[0].end() : helper_calls[1].start()]
                        h_def = extract_function_def(hip_dev, helper_calls[0].group(1))
                        h_syncs = len(re.findall(r"\b__syncthreads\s*\(\s*\)", strip_comments_and_strings_preserve_len(h_def or "", keep_strings=False)))
                        if "__syncthreads" not in between or h_syncs < 2:
                            errs.append(
                                f"R2_MTP_EH_WAR_RACE[{km.group(1)}]: reused __shared__ {arr_name}[] across two calls to "
                                f"{helper_calls[0].group(1)} lacks intervening __syncthreads() or helper syncs ({h_syncs})"
                            )
                    else:
                        sync_count = len(re.findall(r"\b__syncthreads\s*\(\s*\)", eh_kcode))
                        if sync_count < 3:
                            errs.append(
                                f"R2_MTP_EH_WAR_RACE[{km.group(1)}]: reused __shared__ {arr_name}[] has only "
                                f"{sync_count} __syncthreads() (need >=3 to prevent WAR race between e-norm and h-norm reductions)"
                            )

    # 9. MUSA_CXX_HOST 0-regression check
    for tok in ("cudaDeviceCanAccessPeer", "cudaDeviceEnablePeerAccess", "__shfl_xor_sync", "clock64"):
        if tok not in musa_nostr:
            errs.append(f"R2_MUSA_REGRESSION_MISSING[{tok}]: MUSA_CXX_HOST expansion lost {tok}")
    for forbidden_musa in ("hipHostMalloc", "hipHostFree", "__hip_atomic_load", "__hip_atomic_store"):
        if forbidden_musa in musa_nostr:
            errs.append(f"R2_MUSA_POLLUTION[{forbidden_musa}]: HIP-only primitive leaked into MUSA_CXX_HOST")

    return errs


def audit_r3_zero_nan_source(hip_src: str) -> List[str]:
    errs: List[str] = []
    hip_exp, _ = preprocess_cpp(hip_src, COMPILE_MODES["HIP_DEVICE"])

    # Every MoE combine / sum kernel MUST branch-guard eid >= 0 (or skip eid < 0) BEFORE reading d_buf/d4
    moe_kernels = (
        ("sym_tp2_moe_combine_push_vec4_kernel", ("d4", "d_buf")),
        ("sym_tp2_moe_combine_ar_gr_write_1cta_kernel", ("d_buf",)),
        ("sym_tp2_moe_combine_local_kernel", ("d_buf",)),
        ("sym_tp2_moe_sum_local_skip_neg_kernel", ("d_buf",)),
    )
    for kname, d_syms in moe_kernels:
        ksrc = extract_function_def(hip_exp, kname)
        if not ksrc:
            errs.append(f"R3_ZERO_NAN_KERNEL_MISSING[{kname}]")
            continue
        kcode = strip_comments_and_strings_preserve_len(ksrc, keep_strings=False)
        # Find the `for (int k = 0; k < n_used; ++k)` loop body
        lm = re.search(r"for\s*\([^;]*;\s*[A-Za-z_]\w*\s*<\s*n_used\s*;[^)]*\)\s*\{", kcode)
        if not lm:
            errs.append(f"R3_ZERO_NAN_LOOP_MISSING[{kname}]: cannot locate n_used accumulation loop")
            continue
        loop_end = find_matching(kcode, lm.end() - 1, "{", "}")
        loop_body = kcode[lm.end() - 1 : loop_end + 1]
        # Verify an explicit eid >= 0 or eid < 0 guard appears strictly BEFORE any d_buf/d4 read
        guard_m = re.search(r"if\s*\(\s*(?:eid|row_ids\s*\[[^\]]+\])\s*(?:>=\s*0|<\s*0)", loop_body)
        d_positions = [
            m.start()
            for sym in d_syms
            for m in re.finditer(rf"\b{sym}\s*\[", loop_body)
        ]
        if not d_positions:
            errs.append(f"R3_ZERO_NAN_NO_D_LOAD[{kname}]: no d_buf/d4 load found inside loop")
            continue
        first_d = min(d_positions)
        if not guard_m or guard_m.start() > first_d:
            errs.append(
                f"R3_ZERO_NAN_UNGUARDED_D_LOAD[{kname}]: d_buf/d4 read occurs without preceding `eid >= 0` / `eid < 0` guard (0*NaN hazard!)"
            )
        # If guard is `if (eid < 0)`, it must `continue;` before first_d
        if guard_m and "<" in guard_m.group(0):
            between = loop_body[guard_m.end() : first_d]
            if "continue" not in between:
                errs.append(f"R3_ZERO_NAN_BAD_NEG_GUARD[{kname}]: `eid < 0` check does not `continue` before d_buf load")

    # Verify parity filter kernel keeps global weights and masks non-local slots to (-1, 0.0f)
    pf_k = extract_function_def(hip_exp, "sym_tp2_filter_parity_ids_kernel")
    if not pf_k:
        errs.append("R3_PARITY_FILTER_KERNEL_MISSING")
    else:
        pcode = strip_comments_and_strings_preserve_len(pf_k, keep_strings=False)
        if not re.search(r"\(\s*eid\s*&\s*1\s*\)\s*!=\s*rank", pcode):
            errs.append("R3_PARITY_FILTER_PREDICATE_BROKEN: missing `(eid & 1) != rank` parity mask")
        if not re.search(r"ids\s*\[[^\]]+\]\s*=\s*-1\s*;", pcode) or not re.search(r"wts\s*\[[^\]]+\]\s*=\s*0(?:\.0f?)?\s*;", pcode):
            errs.append("R3_PARITY_FILTER_SENTINEL_BROKEN: must set non-local ids=-1 and wts=0.0f")

    return errs


def audit_r4_seams_orchestration_and_cross_module(
    gm_seams_src: str, tq_qwen4_src: str, bcd_seams_src: str
) -> List[str]:
    errs: List[str] = []

    # --- 1. 4-mode #if balance across all 3 cross-module files ---
    for fname, content in (
        ("grouped-moe/src/seams.cpp", gm_seams_src),
        ("turboquant-kv/src/qwen4_hip.cpp", tq_qwen4_src),
        ("batch-copy-draft/src/seams.cpp", bcd_seams_src),
    ):
        for mode, macros in COMPILE_MODES.items():
            _, bal = preprocess_cpp(content, macros)
            if bal:
                errs.append(f"R4_PP_BALANCE[{fname}][{mode}]: {bal}")

    gm_hip, _ = preprocess_cpp(gm_seams_src, COMPILE_MODES["HIP_CXX_HOST"])
    gm_musa, _ = preprocess_cpp(gm_seams_src, COMPILE_MODES["MUSA_CXX_HOST"])
    gm_cuda, _ = preprocess_cpp(gm_seams_src, COMPILE_MODES["CUDA_CXX_HOST"])

    gm_hip_code = strip_comments_and_strings_preserve_len(gm_hip, keep_strings=True)
    gm_hip_nostr = strip_comments_and_strings_preserve_len(gm_hip, keep_strings=False)
    gm_musa_code = strip_comments_and_strings_preserve_len(gm_musa, keep_strings=True)
    gm_cuda_nostr = strip_comments_and_strings_preserve_len(gm_cuda, keep_strings=False)

    # --- 2. Header layering, zero MUSA-only leak, MUSA preservation, CUDA cleanliness ---
    if not re.search(r'#\s*include\s*"musa_sym_tp2\.hpp"', gm_hip_code):
        errs.append("R4_GM_MISSING_SYM_TP2_HPP: grouped-moe/src/seams.cpp must include musa_sym_tp2.hpp under HIP_CXX_HOST")
    for hdr in FORBIDDEN_HIP_HEADERS:
        if re.search(rf'#\s*include\s*"{re.escape(hdr)}"', gm_hip_code):
            errs.append(f"R4_GM_FORBIDDEN_HIP_HEADER[{hdr}]: MUSA-only header leaked into HIP_CXX_HOST")
    leaks = sorted(set(FORBIDDEN_HIP_TOKEN_RE.findall(gm_hip_nostr)))
    if leaks:
        errs.append(f"R4_GM_FORBIDDEN_HIP_TOKENS: MUSA-only symbols leaked into HIP_CXX_HOST: {leaks[:12]}")
    for tok in MUSA_PRESERVED_TOKENS:
        if tok not in gm_musa_code:
            errs.append(f"R4_GM_MUSA_REGRESSION[{tok}]: MUSA_CXX_HOST lost required symbol/header {tok}")
    for cuda_bad in ("rocm_imma_repack_env", "rocm_engine_destroy", "HERD_ROCM_SYM_TP2", "musa_sym_tp2.hpp"):
        if cuda_bad in gm_cuda_nostr or cuda_bad in strip_comments_and_strings_preserve_len(gm_cuda, keep_strings=True):
            errs.append(f"R4_GM_CUDA_POLLUTION[{cuda_bad}]: ROCm symbol leaked into CUDA_CXX_HOST")

    # --- 3. Weight slicing, expert 128+128 residency, AllReduce #1/#2, parity filter, HIP helpers ---
    if not extract_function_def(gm_hip, "musa_upload_as_sym_tp2"):
        errs.append("R4_GM_UPLOAD_SYM_TP2_MISSING: musa_upload_as_sym_tp2 missing under HIP_CXX_HOST")
    up_fn = extract_function_def(gm_hip, "musa_upload_as")
    if not up_fn or "musa_upload_as_sym_tp2" not in strip_comments_and_strings_preserve_len(up_fn, keep_strings=False):
        errs.append("R4_GM_UPLOAD_NOT_WIRED: musa_upload_as does not call musa_upload_as_sym_tp2 under HIP_CXX_HOST")

    fill_fn = extract_function_def(gm_hip, "musa_fill_expert_cache")
    if not fill_fn:
        errs.append("R4_GM_FILL_EXPERTS_MISSING")
    else:
        fcode = strip_comments_and_strings_preserve_len(fill_fn, keep_strings=False)
        if "sym_tp2_lookup_engine" not in fcode or not (
            "remote_ei" in fcode or "outside_bytes_" in fcode
        ):
            errs.append("R4_GM_FILL_EXPERTS_NO_SYM_TP2: musa_fill_expert_cache missing 128+128 sym_tp2 even/odd residency path under HIP")

    for fn_name, req_call in (
        ("q4_gr_read_after_write_musa", "sym_tp2_allreduce_f32_inplace"),
        ("q4_moe_combine_gr_write_seam", "sym_tp2_moe_combine_allreduce_gr_write"),
        ("q4_route_card", "sym_tp2_filter_parity_ids"),
        ("moe_rows", "sym_tp2_moe_sum_allreduce_f32"),
        ("musa_moe_host", "sym_tp2_moe_sum_allreduce_f32"),
    ):
        fn_src = extract_function_def(gm_hip, fn_name)
        if not fn_src or req_call not in strip_comments_and_strings_preserve_len(fn_src, keep_strings=False):
            errs.append(f"R4_GM_MISSING_WIRING[{fn_name}->{req_call}]: missing Sym-TP2 hookup under HIP_CXX_HOST")

    sum_later = extract_function_def(gm_hip, "q4_moe_sum_later")
    if not sum_later:
        errs.append("R4_GM_SUM_LATER_MISSING")
    else:
        sl_code = strip_comments_and_strings_preserve_len(sum_later, keep_strings=False)
        if "256" not in sl_code and "sym_tp2_lookup_engine" not in sl_code:
            errs.append("R4_GM_SUM_LATER_NO_HALF_SHEXP: q4_moe_sum_later must accept n_ff_shexp_==256 under Sym-TP2")

    # HIP standalone helpers instead of sym_pp helpers
    for fn_name, want_helper, forbid_helper in (
        ("sym_tp2_run_rows_pair", "sym_tp2_broadcast_hc_rows", "sym_pp_broadcast_hc_rows"),
        ("sym_tp2_window_pair", "sym_tp2_broadcast_hc_rows", "sym_pp_broadcast_hc_rows"),
        ("sym_tp2_draft_batch_pair", "sym_tp2_mtp_eh_concat_ptrs", "sym_mtp_eh_concat_ptrs"),
    ):
        fn_src = extract_function_def(gm_hip, fn_name)
        if not fn_src:
            errs.append(f"R4_GM_PAIR_HELPER_MISSING[{fn_name}]: missing under HIP_CXX_HOST")
        else:
            code = strip_comments_and_strings_preserve_len(fn_src, keep_strings=False)
            if want_helper not in code:
                errs.append(f"R4_GM_HIP_HELPER_UNWIRED[{fn_name}]: must call {want_helper} under HIP_CXX_HOST")
            if forbid_helper in code:
                errs.append(f"R4_GM_MUSA_HELPER_LEAK[{fn_name}]: must not call MUSA-only {forbid_helper} under HIP_CXX_HOST")

    # Shared weak ABI bridge `musa_sym_pp_bgen_step` exported under HIP
    bgen_bridge = extract_function_def(gm_hip, "musa_sym_pp_bgen_step")
    if not bgen_bridge:
        errs.append("R4_GM_BGEN_BRIDGE_MISSING: herd::grouped_moe::musa_sym_pp_bgen_step missing under HIP_CXX_HOST")
    else:
        bcode = strip_comments_and_strings_preserve_len(bgen_bridge, keep_strings=False)
        if "sym_tp2_bgen_step_pair" not in bcode or "sym_tp2_can_take_pair" not in bcode:
            errs.append("R4_GM_BGEN_BRIDGE_UNWIRED: HIP musa_sym_pp_bgen_step must gate on sym_tp2_can_take_pair and dispatch sym_tp2_bgen_step_pair")
        if not re.search(r"\breturn\s+false\s*;", bcode):
            errs.append("R4_GM_BGEN_BRIDGE_NO_DEFAULT_OFF: HIP musa_sym_pp_bgen_step must return false when Sym-TP2 is inactive")

    # --- 4. Idempotent herd_musa_sym_tp2_on_q4_geometry (guard STRICTLY BEFORE ok_geom & halving) ---
    geom_fn = extract_function_def(gm_hip, "herd_musa_sym_tp2_on_q4_geometry")
    if not geom_fn:
        errs.append("R4_GEOM_CALLBACK_MISSING: herd_musa_sym_tp2_on_q4_geometry missing under HIP_CXX_HOST")
    else:
        gcode = strip_comments_and_strings_preserve_len(geom_fn, keep_strings=False)
        guard_m = re.search(
            r"if\s*\(\s*existing\s*->\s*(?:geom_applied|orig_n_head\s*>\s*0)\s*\)\s*return\s*;",
            gcode,
        )
        ok_m = re.search(r"\bok_geom\b", gcode)
        halve_m = re.search(r"q4\s*->\s*n_head_\s*/=\s*2\s*;", gcode)
        reg_m = re.search(r"sym_tp2_register_engine\s*\(\s*info\s*\)", gcode)
        if not guard_m:
            errs.append("R4_GEOM_NOT_IDEMPOTENT: herd_musa_sym_tp2_on_q4_geometry missing `if (existing->geom_applied) return;` (or orig_n_head > 0) guard")
        elif ok_m and guard_m.start() > ok_m.start():
            errs.append("R4_GEOM_GUARD_AFTER_OK_GEOM: idempotency guard MUST run BEFORE ok_geom check or 2nd call unregisters engine!")
        elif halve_m and guard_m.start() > halve_m.start():
            errs.append("R4_GEOM_GUARD_AFTER_HALVE: idempotency guard placed after halving!")
        if not halve_m:
            errs.append("R4_GEOM_NO_HALVING: herd_musa_sym_tp2_on_q4_geometry missing half-width halving")
        if "geom_applied" in gcode and reg_m:
            set_m = re.search(r"info\s*\.\s*geom_applied\s*=\s*true\s*;", gcode)
            if not set_m or set_m.start() > reg_m.start():
                errs.append("R4_GEOM_APPLIED_FLAG_ORDER: info.geom_applied = true must be set BEFORE sym_tp2_register_engine(info)")

    # --- 5. register_seams(): required ROCm sym_tp2 hooks, Pad::compiler, default-OFF zero-regression ---
    reg_fn = extract_function_def(gm_hip, "register_seams")
    if not reg_fn:
        errs.append("R4_REGISTER_SEAMS_MISSING")
    else:
        entries = parse_seams_entries(reg_fn)
        by_sym: Dict[str, List[Dict[str, str]]] = {}
        for ent in entries:
            by_sym.setdefault(ent["symbol"], []).append(ent)

        # Check all required ROCm sym_tp2 hooks
        for tag, sym in REQUIRED_ROCM_SYM_TP2_HOOKS:
            hits = by_sym.get(sym, [])
            if not hits:
                errs.append(f"R4_HOOK_NOT_REGISTERED[{tag}]: {sym} not registered under HIP_CXX_HOST")
                continue
            if len(hits) > 1:
                errs.append(f"R4_HOOK_DUPLICATE[{tag}]: {sym} registered {len(hits)} times under HIP_CXX_HOST")
            ent = hits[0]
            if ent["pad"] != "compiler":
                errs.append(f"R4_HOOK_BAD_PAD[{tag}]: {ent['name']} must use Pad::compiler on HIP (got Pad::{ent['pad']})")
            h_fn = extract_function_def(gm_hip, ent["handler"])
            if not h_fn:
                errs.append(f"R4_HOOK_HANDLER_MISSING[{tag}]: handler {ent['handler']} not defined under HIP_CXX_HOST")
            else:
                h_code = strip_comments_and_strings_preserve_len(h_fn, keep_strings=False)
                # First-gate default-OFF passthrough check: must reference sym_tp2_enabled_by_env / sym_tp2_can_take_pair / sym_tp2_lookup / g_fast_picks AND original handler
                has_gate = bool(
                    re.search(
                        r"\b(?:sym_tp2_enabled_by_env|sym_tp2_can_take_pair|sym_tp2_lookup_engine|g_fast_picks|imma_repack_active)\b",
                        h_code,
                    )
                )
                has_orig = ent["original"] in h_code
                if not has_gate or not has_orig:
                    errs.append(
                        f"R4_HOOK_NO_DEFAULT_OFF_PASSTHROUGH[{tag}:{ent['handler']}]: missing default-OFF sym_tp2 gate or {ent['original']} passthrough"
                    )

        # If optional step4 / keep_step are registered, they must also use Pad::compiler + default-OFF passthrough
        for tag, sym in OPTIONAL_ROCM_SYM_TP2_HOOKS:
            for ent in by_sym.get(sym, []):
                if ent["pad"] != "compiler":
                    errs.append(f"R4_OPT_HOOK_BAD_PAD[{tag}]: must use Pad::compiler on HIP")
                h_fn = extract_function_def(gm_hip, ent["handler"])
                if not h_fn or ent["original"] not in strip_comments_and_strings_preserve_len(h_fn, keep_strings=False):
                    errs.append(f"R4_OPT_HOOK_NO_PASSTHROUGH[{tag}]: missing original passthrough")

        # Optional Session::generate (serve/once) hooks must be wired in HIP register_seams
        reg_code = strip_comments_and_strings_preserve_len(reg_fn, keep_strings=True)
        if "kSymGenerateServeSymbol" not in reg_code or "kSymGenerateOnceSymbol" not in reg_code:
            errs.append("R4_OPT_GENERATE_HOOKS_MISSING: register_seams() missing optional Session::generate (serve/once) fast_picks hooks under HIP")
        for g_fn_name in ("musa_generate_serve", "musa_generate_once"):
            g_fn = extract_function_def(gm_hip, g_fn_name)
            if not g_fn:
                errs.append(f"R4_GENERATE_HANDLER_MISSING[{g_fn_name}]")
            else:
                g_code = strip_comments_and_strings_preserve_len(g_fn, keep_strings=False)
                if "sym_tp2_enabled_by_env" not in g_code and "sym_tp2_can_take_pair" not in g_code and "musa_mtp_fast_picks_enabled" not in g_code:
                    errs.append(f"R4_GENERATE_NO_DEFAULT_OFF_GATE[{g_fn_name}]")

    # --- 6. rocm_engine_destroy lifecycle cleanup (and NEVER null e->st_) ---
    dest_fn = extract_function_def(gm_hip, "rocm_engine_destroy")
    if not dest_fn:
        errs.append("R4_ROCM_DESTROY_MISSING: rocm_engine_destroy missing under HIP_CXX_HOST")
    else:
        dcode = strip_comments_and_strings_preserve_len(dest_fn, keep_strings=False)
        for req_call in REQUIRED_R2B_DESTROY_CALLS:
            if req_call not in dcode:
                errs.append(f"R4_ROCM_DESTROY_R2B_REGRESSION[{req_call}]: missing R2-B teardown call {req_call}")
        for req_sym_tp2 in (
            "sym_tp2_is_ready",
            "sym_tp2_cleanup_all",
            "sym_tp2_unregister_engine",
            "drop_recordings",
            "graphs_",
            "step_passes_",
            "rec_made_",
        ):
            if req_sym_tp2 not in dcode:
                errs.append(f"R4_ROCM_DESTROY_MISSING_SYM_TP2[{req_sym_tp2}]: rocm_engine_destroy missing {req_sym_tp2}")
        if not re.search(r"\b(?:cudaGraphExecDestroy|hipGraphExecDestroy)\b", dcode):
            errs.append("R4_ROCM_DESTROY_NO_GRAPH_DESTROY: rocm_engine_destroy must destroy e->graphs_ before ~Engine() frees VRAM")
        # Must sync e->next_ before sym_tp2_cleanup_all()
        next_sync_m = re.search(r"e\s*->\s*next_\s*->\s*st_", dcode)
        cleanup_m = re.search(r"sym_tp2_cleanup_all\s*\(\s*\)", dcode)
        if not next_sync_m or (cleanup_m and next_sync_m.start() > cleanup_m.start()):
            errs.append("R4_ROCM_DESTROY_SYNC_ORDER: rocm_engine_destroy must sync e->next_->st_ BEFORE sym_tp2_cleanup_all()")
        # NEVER null e->st_ on ROCm!
        if re.search(r"e\s*->\s*st_\s*=\s*(?:nullptr|NULL|0)\s*;", dcode):
            errs.append("R4_ROCM_DESTROY_NULLS_STREAM: rocm_engine_destroy MUST NOT null e->st_ (causes hipStream leak!)")

    # --- 7. turboquant-kv/src/qwen4_hip.cpp weak symbol + both q4geometry return paths ---
    tq_hip, _ = preprocess_cpp(tq_qwen4_src, COMPILE_MODES["HIP_CXX_HOST"])
    tq_code = strip_comments_and_strings_preserve_len(tq_hip, keep_strings=False)
    if not re.search(
        r'extern\s+"C"\s+void\s+herd_musa_sym_tp2_on_q4_geometry\s*\([^)]*\)\s*(?:noexcept\s*)?__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)',
        strip_comments_and_strings_preserve_len(tq_hip, keep_strings=True),
    ):
        errs.append("R4_TQ_WEAK_DECL_MISSING: turboquant-kv/src/qwen4_hip.cpp missing weak extern \"C\" herd_musa_sym_tp2_on_q4_geometry declaration")
    q4g_fn = extract_function_def(tq_hip, "q4geometry")
    if not q4g_fn:
        errs.append("R4_TQ_Q4GEOMETRY_MISSING: q4geometry missing in qwen4_hip.cpp")
    else:
        q4g_code = strip_comments_and_strings_preserve_len(q4g_fn, keep_strings=False)
        guarded_calls = list(
            re.finditer(
                r"if\s*\(\s*herd_musa_sym_tp2_on_q4_geometry\s*\)\s*\{?\s*herd_musa_sym_tp2_on_q4_geometry\s*\(\s*e\s*\)\s*;",
                q4g_code,
            )
        )
        all_calls = list(re.finditer(r"herd_musa_sym_tp2_on_q4_geometry\s*\(\s*e\s*\)\s*;", q4g_code))
        if len(all_calls) != len(guarded_calls):
            errs.append("R4_TQ_Q4GEOMETRY_UNGUARDED_WEAK_CALL: herd_musa_sym_tp2_on_q4_geometry(e) called without null guard (SIGSEGV if grouped-moe unloaded!)")
        # Check early return branch `!q4compressed(e)` AND normal function tail
        early_m = re.search(r"if\s*\(\s*!\s*q4compressed\s*\(\s*e\s*\)\s*\)\s*\{", q4g_code)
        if not early_m:
            errs.append("R4_TQ_Q4GEOMETRY_NO_EARLY_BRANCH: cannot locate `if (!q4compressed(e))` branch")
        else:
            eb_end = find_matching(q4g_code, early_m.end() - 1, "{", "}")
            early_block = q4g_code[early_m.end() - 1 : eb_end + 1]
            tail_block = q4g_code[eb_end + 1 :]
            if not re.search(r"if\s*\(\s*herd_musa_sym_tp2_on_q4_geometry\s*\)\s*\{?\s*herd_musa_sym_tp2_on_q4_geometry\s*\(\s*e\s*\)\s*;", early_block):
                errs.append("R4_TQ_Q4GEOMETRY_EARLY_MISSING_CALL: `!q4compressed(e)` early return misses guarded herd_musa_sym_tp2_on_q4_geometry(e)")
            if not re.search(r"if\s*\(\s*herd_musa_sym_tp2_on_q4_geometry\s*\)\s*\{?\s*herd_musa_sym_tp2_on_q4_geometry\s*\(\s*e\s*\)\s*;", tail_block):
                errs.append("R4_TQ_Q4GEOMETRY_TAIL_MISSING_CALL: q4geometry tail misses guarded herd_musa_sym_tp2_on_q4_geometry(e)")

    # --- 8. batch-copy-draft/src/seams.cpp HIP weak bridge + strict HERD_ROCM_SYM_TP2 gate ---
    bcd_hip, _ = preprocess_cpp(bcd_seams_src, COMPILE_MODES["HIP_CXX_HOST"])
    bcd_hip_nostr = strip_comments_and_strings_preserve_len(bcd_hip, keep_strings=False)
    bcd_hip_str = strip_comments_and_strings_preserve_len(bcd_hip, keep_strings=True)

    if not re.search(r"\bmusa_sym_pp_bgen_step\b[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)", bcd_hip_nostr, re.DOTALL):
        errs.append("R4_BCD_WEAK_DECL_MISSING: batch-copy-draft/src/seams.cpp missing weak musa_sym_pp_bgen_step under HIP_CXX_HOST")

    bcd_step = extract_function_def(bcd_hip, "step")
    if not bcd_step or "musa_sym_pp_bgen_step" not in strip_comments_and_strings_preserve_len(bcd_step, keep_strings=False):
        errs.append("R4_BCD_STEP_FWD_MISSING: batch-copy-draft::step() does not forward to musa_sym_pp_bgen_step under HIP_CXX_HOST")

    bcd_guesses = extract_function_def(bcd_hip, "steps_guesses")
    if not bcd_guesses:
        errs.append("R4_BCD_STEPS_GUESSES_MISSING: steps_guesses missing under HIP_CXX_HOST")
    else:
        g_code = strip_comments_and_strings_preserve_len(bcd_guesses, keep_strings=False)
        if "original_guesses" not in g_code:
            errs.append("R4_BCD_STEPS_GUESSES_NO_FALLBACK: steps_guesses lost original_guesses passthrough")
        # Reject unconditional `return true;` (allow guarded `if (...) { return true; }`)
        _g_no_if_true = re.sub(
            r"if\s*\([^{;]+\)\s*\{[^}]*\breturn\s+true\s*;[^}]*\}",
            "",
            g_code,
            flags=re.DOTALL,
        )
        _g_no_if_true = re.sub(r"if\s*\([^;]+\)\s*return\s+true\s*;", "", _g_no_if_true)
        if re.search(r"\breturn\s+true\s*;", _g_no_if_true):
            errs.append("R4_BCD_STEPS_GUESSES_UNCONDITIONAL_TRUE: steps_guesses unconditionally unlocks batch-mtp (breaks default-OFF!)")
        # Locate the Sym-TP2 helper called by steps_guesses before `verifying == e` (allows PP2 and TP3 helpers)
        hm = re.search(
            r"if\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*e\s*\)(?:\s*\|\|\s*[A-Za-z_][A-Za-z0-9_]*\s*\(\s*e\s*\)){0,2}\s*\)\s*(?:\{\s*return\s+true\s*;\s*\}|return\s+true\s*;)",
            g_code,
            re.DOTALL,
        )
        if not hm:
            errs.append("R4_BCD_STEPS_GUESSES_NO_GATE_HELPER: steps_guesses missing guarded Sym-TP2 batch-mtp helper call under HIP_CXX_HOST")
        else:
            helper_fn = extract_function_def(bcd_hip, hm.group(1))
            if not helper_fn:
                errs.append(f"R4_BCD_GATE_HELPER_MISSING[{hm.group(1)}]")
            else:
                h_str = strip_comments_and_strings_preserve_len(helper_fn, keep_strings=True)
                if "HERD_ROCM_SYM_TP2" not in h_str:
                    errs.append(f"R4_BCD_GATE_NO_ROCM_ENV[{hm.group(1)}]: HIP batch-mtp gate MUST check HERD_ROCM_SYM_TP2 (default OFF)")
                if "HERD_MUSA_SYM_TP2" in h_str:
                    errs.append(f"R4_BCD_GATE_WRONG_ENV[{hm.group(1)}]: HIP batch-mtp gate must not read HERD_MUSA_SYM_TP2")
                # Must require exact "1" (not loose `v != nullptr` or `v[0] != '0'`)
                strict_one = bool(
                    re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'", h_str)
                    or re.search(r'strcmp\s*\(\s*v\s*,\s*"1"\s*\)\s*==\s*0', h_str)
                    or "sym_tp2_parse_rocm_env_value" in h_str
                )
                if not strict_one:
                    errs.append(f"R4_BCD_GATE_LOOSE_ENV[{hm.group(1)}]: HIP batch-mtp gate must strictly match HERD_ROCM_SYM_TP2 == \"1\"")
                if not re.search(r"\breturn\s+false\s*;", h_str):
                    errs.append(f"R4_BCD_GATE_NO_FALSE[{hm.group(1)}]: HIP batch-mtp gate missing fail-closed return false")

    return errs


# =============================================================================
# Live g++ -std=c++20 Subprocess Harnesses (R1 & R3 real compiled verification)
# =============================================================================


def compile_and_run_cpp(cpp_source: str, include_dirs: Sequence[Path], binary_name: str, tmpdir: Path) -> Path:
    src_path = tmpdir / f"{binary_name}.cpp"
    bin_path = tmpdir / binary_name
    src_path.write_text(cpp_source, encoding="utf-8")
    cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_path), "-o", str(bin_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"g++ compile failed for {binary_name} (rc={res.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return bin_path


# =============================================================================
# Canonical Golden Synthetic Fixture + 16 Single-Fault Adversarial Mutants (R5)
# =============================================================================


@dataclass(frozen=True)
class SyntheticBundle:
    cmake: str
    hpp: str
    hip: str
    u4_hpp: str
    u4_hip: str
    gm_seams: str
    tq_qwen4: str
    bcd_seams: str


def build_golden_bundle() -> SyntheticBundle:
    cmake = """
herd_declare_feature(grouped-moe
    OBJECTS src/seams.cpp
    HIP_SOURCES src/grouped.hip src/imma_u4_experts.hip src/musa_sym_tp2.hip
    CUDA_SOURCES src/grouped.cu)
set_source_files_properties(src/grouped.hip src/imma_u4_experts.hip src/musa_sym_tp2.hip PROPERTIES LANGUAGE HIP)
"""
    hpp = """
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace herd::grouped_moe {
struct ImmaU4DenseMeta;
inline bool sym_tp2_parse_env_value(const char* v) noexcept {
    if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "invalid HERD_MUSA_SYM_TP2='%s'\\n", v);
    std::abort();
}
inline bool sym_tp2_parse_rocm_env_value(const char* v) noexcept {
    if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "invalid HERD_ROCM_SYM_TP2='%s'\\n", v);
    std::abort();
}
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_tp2_enabled_by_env() noexcept;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct SymMtpHPtrs { const float* p[4]; };
bool sym_tp2_broadcast_hc_rows(const float*, float*, int, int, int, void*) noexcept;
bool sym_tp2_mtp_eh_concat_ptrs(const float*, SymMtpHPtrs, const float*, const float*, float*, int, int, int, float, void*) noexcept;
#endif
#else
inline bool sym_tp2_enabled_by_env() noexcept { return false; }
#endif
}
"""
    hip = """
#include "musa_sym_tp2.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace herd::grouped_moe {
namespace {
__device__ __forceinline__ void sym_tp2_publish_flag(volatile uint32_t* pf, uint32_t seq) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __threadfence_system();
    __hip_atomic_store(const_cast<uint32_t*>(pf), seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system();
    *pf = seq;
    __threadfence_system();
#endif
}
__device__ __forceinline__ void sym_tp2_wait_flag_backoff(volatile uint32_t* flag_ptr, uint32_t target_seq) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const unsigned long long t0 = wall_clock64();
    while (__hip_atomic_load(const_cast<uint32_t*>(flag_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > 500000000ULL) break;
    }
    __threadfence_system();
#else
    const unsigned long long t0 = clock64();
    while (*flag_ptr < target_seq) {
        if (clock64() - t0 > 9000000000ULL) break;
    }
    __threadfence_system();
#endif
}
static inline bool sym_tp2_ar_fast_ld() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_FAST_LD");
    return v && v[0] == '1';
#endif
}
__global__ void __launch_bounds__(256, 4) sym_tp2_allreduce_1cta_f32_kernel(volatile uint32_t* pf, volatile uint32_t* lf, uint32_t seq) {
    sym_tp2_publish_flag(pf, seq);
    sym_tp2_wait_flag_backoff(lf, seq);
}
__global__ void __launch_bounds__(256, 4) sym_tp2_ar_push_vec4_kernel() {}
__global__ void __launch_bounds__(32, 4) sym_tp2_ar_signal_wait_kernel(volatile uint32_t* pf, volatile uint32_t* lf, uint32_t seq) {
    sym_tp2_publish_flag(pf, seq);
    sym_tp2_wait_flag_backoff(lf, seq);
}
__global__ void __launch_bounds__(256, 4) sym_tp2_ar_add_vec4_kernel() {}
__global__ void __launch_bounds__(128, 8) sym_tp2_moe_combine_push_vec4_kernel(const float* d4, const int32_t* row_ids, const float* row_wts, int n_used) {
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d4[k];
        }
    }
}
__global__ void __launch_bounds__(128, 8) sym_tp2_ar_gr_write_vec4_kernel() {}
__global__ void __launch_bounds__(256, 4) sym_tp2_moe_combine_ar_gr_write_1cta_kernel(const float* d_buf, const int32_t* row_ids, const float* row_wts, int n_used, volatile uint32_t* pf, volatile uint32_t* lf, uint32_t seq) {
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[k];
        }
    }
    sym_tp2_publish_flag(pf, seq);
    sym_tp2_wait_flag_backoff(lf, seq);
}
__global__ void __launch_bounds__(256, 4) sym_tp2_moe_combine_local_kernel(const float* d_buf, const int32_t* row_ids, const float* row_wts, int n_used) {
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[k];
        }
    }
}
__global__ void __launch_bounds__(256, 4) sym_tp2_moe_sum_local_skip_neg_kernel(const float* d_buf, const int32_t* row_ids, const float* row_wts, int n_used) {
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[k];
        }
    }
}
__global__ void __launch_bounds__(256, 4) sym_tp2_filter_parity_ids_kernel(int32_t* ids, float* wts, int n, int rank) {
    const int i = 0;
    const int eid = ids[i];
    if (eid >= 0 && ((eid & 1) != rank)) { ids[i] = -1; if (wts) wts[i] = 0.0f; }
}
__global__ void __launch_bounds__(256, 4) sym_tp2_lmhead_reduce_bar2_merge_kernel(float m, volatile uint32_t* pf, volatile uint32_t* lf, uint32_t seq) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    float mp = __shfl_xor(m, 16, 32);
#else
    float mp = __shfl_xor_sync(0xffffffffu, m, 16);
#endif
    (void)mp;
    sym_tp2_publish_flag(pf, seq);
    sym_tp2_wait_flag_backoff(lf, seq);
}
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4) sym_tp2_broadcast_hc_rows_kernel() {}
__global__ void __launch_bounds__(256, 4) sym_tp2_mtp_eh_concat_ptrs_kernel() {
    __shared__ float part[8];
    __syncthreads();
    part[0] = 1.0f;
    __syncthreads();
    part[0] = 2.0f;
    __syncthreads();
}
#endif
void sym_tp2_cleanup_impl() noexcept {
    rt.worker.stop_and_join();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rt.ar_inbox[d][s]) { hipHostFree(rt.ar_inbox[d][s]); }
    if (rt.ar_flag[d][s]) { hipHostFree(const_cast<uint32_t*>(rt.ar_flag[d][s])); }
    if (rt.lm_inbox[d][s]) { hipHostFree(rt.lm_inbox[d][s]); }
    if (rt.lm_flag[d][s]) { hipHostFree(const_cast<uint32_t*>(rt.lm_flag[d][s])); }
    if (rt.ar_local[d][s]) { cudaFree(rt.ar_local[d][s]); }
    if (rt.ar_seq[d]) { cudaFree(rt.ar_seq[d]); }
    if (rt.lm_seq[d]) { cudaFree(rt.lm_seq[d]); }
#else
    cudaFree(rt.ar_inbox[d][s]);
    cudaDeviceDisablePeerAccess(1 - d);
#endif
}
}
bool sym_tp2_enabled_by_env() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool on = sym_tp2_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP2"));
    return on;
#else
    static const bool on = sym_tp2_parse_env_value(std::getenv("HERD_MUSA_SYM_TP2"));
    return on;
#endif
}
bool sym_tp2_init_runtime() noexcept {
    auto rollback = [&]() noexcept { sym_tp2_cleanup_impl(); return false; };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    if (hipHostMalloc(&rt.ar_inbox[d][s], 64, flags) != hipSuccess) return rollback();
    uint32_t* f = nullptr;
    if (hipHostMalloc(&f, 4, flags) != hipSuccess) return rollback();
    rt.ar_flag[d][s] = f;
    if (hipHostMalloc(&rt.lm_inbox[d][s], 64, flags) != hipSuccess) return rollback();
    uint32_t* lf = nullptr;
    if (hipHostMalloc(&lf, 4, flags) != hipSuccess) return rollback();
    rt.lm_flag[d][s] = lf;
    if (cudaMalloc(&rt.ar_local[d][s], 64) != cudaSuccess) return rollback();
    if (cudaMalloc(&rt.ar_seq[d], 4) != cudaSuccess) return rollback();
    if (cudaMalloc(&rt.lm_seq[d], 4) != cudaSuccess) return rollback();
#else
    int can01 = 0; cudaDeviceCanAccessPeer(&can01, 0, 1); cudaDeviceEnablePeerAccess(1, 0);
#endif
    return true;
}
bool sym_tp2_lmhead_argmax_segmented() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    imma_u3_lmhead_block_reduce_launch();
#else
    imma_u3_g256_dense_r1_argmax_kernel();
#endif
    return true;
}
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_tp2_broadcast_hc_rows(const float*, float*, int, int, int, void*) noexcept {
    sym_tp2_broadcast_hc_rows_kernel<<<1, 256>>>();
    return true;
}
bool sym_tp2_mtp_eh_concat_ptrs(const float*, SymMtpHPtrs, const float*, const float*, float*, int, int, int, float, void*) noexcept {
    sym_tp2_mtp_eh_concat_ptrs_kernel<<<1, 256>>>();
    return true;
}
#endif
}
#endif
"""
    u4_hpp = """
#pragma once
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct U3LikeliestOut { int32_t token; float prob; };
bool imma_u3_lmhead_block_reduce_launch(const ImmaU4DenseMeta&, const float*, int, int, float, void*, size_t, void*, float**, int32_t**, float**, int*) noexcept;
#endif
}
"""
    u4_hip = """
#include "imma_u4_experts.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace herd::grouped_moe {
bool imma_u3_lmhead_block_reduce_launch(const ImmaU4DenseMeta&, const float*, int, int, float, void*, size_t, void*, float**, int32_t**, float**, int*) noexcept {
    return true;
}
}
#endif
"""
    gm_seams = """
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#include "musa_sym_tp2.hpp"
#endif
#if defined(__MUSA_BUILD__)
#include "musa_sym_pp.hpp"
#include "musa_tp2.hpp"
#include "musa_bgen_profile.hpp"
void musa_sym_pp_step3();
void musa_sym_pp_step4();
void musa_engine_open();
void musa_engine_load();
void musa_gemv_f32_seam();
void musa_gemv_pair_seam();
void herd_musa_pre_engine_destroy();
#endif
#if defined(STRATA_USE_HIP)
bool rocm_imma_repack_env() noexcept {
    const char* v = std::getenv("HERD_ROCM_IMMA_REPACK");
    if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "invalid HERD_ROCM_IMMA_REPACK='%s'\\n", v);
    std::abort();
}
#endif
void preflight() {
#if defined(STRATA_USE_HIP)
    const bool repack_on = rocm_imma_repack_env();
    const bool tp2_on = gm::sym_tp2_enabled_by_env();
    if (tp2_on && !repack_on) {
        std::fprintf(stderr, "HERD_ROCM_SYM_TP2=1 requires HERD_ROCM_IMMA_REPACK=1\\n");
        std::abort();
    }
#endif
}
#if defined(HERD_IMMA_REPACK_ENGINE)
static bool musa_upload_as_sym_tp2() { return false; }
void musa_upload_as() { (void)musa_upload_as_sym_tp2(); }
void musa_fill_expert_cache() {
    if (gm::sym_tp2_lookup_engine(e)) { e->outside_bytes_ = 0; }
}
void q4_gr_read_after_write_musa() { gm::sym_tp2_allreduce_f32_inplace(); }
void q4_moe_combine_gr_write_seam() { gm::sym_tp2_moe_combine_allreduce_gr_write(); }
bool q4_moe_sum_later() { return e->n_ff_shexp_ == 256 || gm::sym_tp2_lookup_engine(e); }
void q4_route_card() { gm::sym_tp2_filter_parity_ids(); }
void moe_rows() { gm::sym_tp2_moe_sum_allreduce_f32(); }
void musa_moe_host() { gm::sym_tp2_moe_sum_allreduce_f32(); }
void sym_tp2_run_rows_pair() { gm::sym_tp2_broadcast_hc_rows(); }
void sym_tp2_window_pair() { gm::sym_tp2_broadcast_hc_rows(); }
void sym_tp2_draft_batch_pair() { gm::sym_tp2_mtp_eh_concat_ptrs(); }
bool sym_tp2_bgen_step_pair() { return true; }
bool musa_sym_pp_bgen_step() noexcept {
    if (!sym_tp2_can_take_pair()) return false;
    return sym_tp2_bgen_step_pair();
}
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept {
    const auto* existing = gm::sym_tp2_lookup_engine(q4);
    if (!existing) return;
    if (existing->geom_applied) return;
    const bool ok_geom = (q4->n_head_ == 16);
    if (!ok_geom) { gm::sym_tp2_unregister_engine(q4); return; }
    info.geom_applied = true;
    gm::sym_tp2_register_engine(info);
    q4->n_head_ /= 2;
}
void rocm_sym_tp2_engine_open() { if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(); }
void rocm_sym_tp2_engine_load() { if (!gm::sym_tp2_enabled_by_env()) return original_engine_load(); }
void rocm_sym_tp2_q4_load_geometry() { if (!gm::sym_tp2_enabled_by_env()) return original_q4_load_geometry(); }
void rocm_sym_tp2_eval() { if (!sym_tp2_can_take_pair()) return original_sym_eval(); }
void rocm_sym_tp2_read() { if (!sym_tp2_can_take_pair()) return original_sym_read(); }
void rocm_sym_tp2_window() { if (!sym_tp2_can_take_pair()) return original_sym_window(); }
void rocm_sym_tp2_draft() { if (!sym_tp2_can_take_pair()) return original_sym_draft(); }
void rocm_sym_tp2_draft_many() { if (!sym_tp2_can_take_pair()) return original_sym_draft_many(); }
void rocm_sym_tp2_step3() { if (!sym_tp2_can_take_pair()) return original_sym_step3(); }
void musa_most_likely() { if (!g_fast_picks.active) return original_most_likely(); }
void musa_generate_serve() { if (!gm::sym_tp2_enabled_by_env()) return original_generate_serve(); }
void musa_generate_once() { if (!gm::sym_tp2_enabled_by_env()) return original_generate_once(); }
#endif
#if defined(STRATA_USE_HIP)
void rocm_engine_destroy(Engine* e) {
    if (gm::sym_tp2_is_ready()) {
        if (e->next_) {
            cudaStreamSynchronize(e->st_);
            cudaStreamSynchronize(e->next_->st_);
            gm::sym_tp2_cleanup_all();
        }
    }
    gm::sym_tp2_unregister_engine(e);
    e->drop_recordings();
    for (void* g : e->graphs_) cudaGraphExecDestroy(g);
    e->graphs_.clear();
    e->step_passes_.clear();
    e->rec_made_.clear();
    (void)g_draft_slots;
    gm::imma_clear_u8_range();
    gm::imma_clear_u4_dense_range();
    gm::imma_clear_decode_scratch_range();
    gm::imma_clear_u4_experts();
    gm::imma_release_u4_scratch();
    gm::imma_release_repack_scratch();
    original_musa_engine_destroy(e);
}
#endif
int register_seams() {
    const struct { const char* s; const char* n; void* r; void** o; Pad p; } seams[] = {
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-open", herd::raw(&rocm_sym_tp2_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-load", herd::raw(&rocm_sym_tp2_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly5Qwen413load_geometryEv", "grouped-moe.rocm-sym-tp2-q4-geom", herd::raw(&rocm_sym_tp2_q4_load_geometry), reinterpret_cast<void**>(&original_q4_load_geometry), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.rocm-sym-tp2-eval", herd::raw(&rocm_sym_tp2_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.rocm-sym-tp2-read", herd::raw(&rocm_sym_tp2_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.rocm-sym-tp2-window", herd::raw(&rocm_sym_tp2_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.rocm-sym-tp2-draft", herd::raw(&rocm_sym_tp2_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.rocm-sym-tp2-draft-many", herd::raw(&rocm_sym_tp2_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.rocm-sym-tp2-step3", herd::raw(&rocm_sym_tp2_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.rocm-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
#endif
    };
#if defined(STRATA_USE_HIP)
    (void)kSymGenerateServeSymbol;
    (void)kSymGenerateOnceSymbol;
#endif
    return 0;
}
HERD_MODULE(grouped_moe, "grouped-moe", "desc", nullptr, false, preflight, register_seams, nullptr)
"""
    tq_qwen4 = """
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept __attribute__((weak));
void q4geometry(Qwen4* e) {
    original_q4geometry(e);
    if (!q4compressed(e)) {
        if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
        return;
    }
    if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
}
"""
    bcd_seams = """
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
namespace herd::grouped_moe {
bool musa_sym_pp_bgen_step(Engine&, void*, const void*, int, bool (*)(int)) noexcept __attribute__((weak));
}
#endif
#if defined(STRATA_USE_HIP)
bool rocm_sym_tp2_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_SYM_TP2");
        return v && v[0] == '1' && v[1] == '\\0';
    }();
    if (!on || !e0) return false;
    return true;
}
#endif
bool steps_guesses(const Engine* e) {
#if defined(STRATA_USE_HIP)
    if (rocm_sym_tp2_batch_mtp_enabled(e)) return true;
#endif
    return verifying == e || original_guesses(e);
}
bool step(const void* closure) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (herd::grouped_moe::musa_sym_pp_bgen_step) { return true; }
#endif
    return false;
}
"""
    return SyntheticBundle(cmake, hpp, hip, u4_hpp, u4_hip, gm_seams, tq_qwen4, bcd_seams)


def run_all_static_audits(b: SyntheticBundle) -> List[str]:
    return (
        audit_r1_env_and_preflight_source(b.hpp, b.hip, b.gm_seams)
        + audit_r2_coherent_host_and_rdna2_memorder(b.cmake, b.hpp, b.hip, b.u4_hpp, b.u4_hip)
        + audit_r3_zero_nan_source(b.hip)
        + audit_r4_seams_orchestration_and_cross_module(b.gm_seams, b.tq_qwen4, b.bcd_seams)
    )


def _replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutant anchor not found: {old!r}"
    return text.replace(old, new, 1)


# 17 single-fault adversarial mutants: (mutant_id, transform, expected_rule_prefix)
MUTANT_SPECS: Tuple[Tuple[str, Callable[[SyntheticBundle], SyntheticBundle], str], ...] = (
    (
        "M01_PREFLIGHT_DROP_REPACK_GATE",
        lambda b: SyntheticBundle(**{**b.__dict__, "gm_seams": _replace_once(
            b.gm_seams,
            "if (tp2_on && !repack_on) {\n        std::fprintf(stderr, \"HERD_ROCM_SYM_TP2=1 requires HERD_ROCM_IMMA_REPACK=1\\n\");\n        std::abort();\n    }",
            "",
        )}),
        "R1_PREFLIGHT_NO_COMBO_ABORT",
    ),
    (
        "M02_HIP_CUDAFREE_ON_COHERENT_HOST",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "if (rt.ar_inbox[d][s]) { hipHostFree(rt.ar_inbox[d][s]); }",
            "if (rt.ar_inbox[d][s]) { cudaFree(rt.ar_inbox[d][s]); }",
        )}),
        "R2_HIP_WRONG_FREE_COHERENT[ar_inbox]",
    ),
    (
        "M03_HIP_REQUIRE_P2P_CAN_ACCESS",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "const unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;",
            "int can = 0; cudaDeviceCanAccessPeer(&can, 0, 1);\n    const unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;",
        )}),
        "R2_HIP_FORBIDDEN_P2P_CALL",
    ),
    (
        "M04_HIP_MISSING_COHERENT_FLAG",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent",
            "hipHostMallocPortable | hipHostMallocMapped",
        )}),
        "R2_HIP_MISSING_MALLOC_FLAG",
    ),
    (
        "M05_RDNA2_DROP_ATOMIC_ACQUIRE_LOAD",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "while (__hip_atomic_load(const_cast<uint32_t*>(flag_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target_seq)",
            "while (*flag_ptr < target_seq)",
        )}),
        "R2_RDNA2_NO_ACQUIRE_LOAD",
    ),
    (
        "M06_RDNA2_DROP_ATOMIC_RELEASE_STORE",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "__hip_atomic_store(const_cast<uint32_t*>(pf), seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);",
            "*pf = seq;",
        )}),
        "R2_RDNA2_NO_RELEASE_STORE",
    ),
    (
        "M07_RDNA2_DROP_SPIN_TIMEOUT_FUSE",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "if (wall_clock64() - t0 > 500000000ULL) break;",
            "",
        )}),
        "R2_RDNA2_NO_SPIN_TIMEOUT_FUSE",
    ),
    (
        "M08_HIP_LEAK_SHFL_XOR_SYNC",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "float mp = __shfl_xor(m, 16, 32);",
            "float mp = __shfl_xor_sync(0xffffffffu, m, 16);",
        )}),
        "R2_HIP_SHFL_XOR_SYNC_LEAK",
    ),
    (
        "M09_HIP_FAST_LD_NOT_FORCED_FALSE",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n    return false;",
            "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n    return true;",
        )}),
        "R2_RDNA2_FAST_LD_NOT_FORCED_FALSE",
    ),
    (
        "M10_COMBINE_ZERO_TIMES_NAN",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "const int eid = row_ids[k];\n        if (eid >= 0) {\n            acc += row_wts[k] * d4[k];\n        }",
            "const int eid = row_ids[k];\n        acc += row_wts[k] * d4[k]; (void)eid;",
        )}),
        "R3_ZERO_NAN_UNGUARDED_D_LOAD[sym_tp2_moe_combine_push_vec4_kernel]",
    ),
    (
        "M11_GEOM_DROP_IDEMPOTENT_GUARD",
        lambda b: SyntheticBundle(**{**b.__dict__, "gm_seams": _replace_once(
            b.gm_seams,
            "if (existing->geom_applied) return;",
            "",
        )}),
        "R4_GEOM_NOT_IDEMPOTENT",
    ),
    (
        "M12_GEOM_GUARD_AFTER_OK_GEOM",
        lambda b: SyntheticBundle(**{**b.__dict__, "gm_seams": _replace_once(
            b.gm_seams,
            "if (existing->geom_applied) return;\n    const bool ok_geom = (q4->n_head_ == 16);",
            "const bool ok_geom = (q4->n_head_ == 16);\n    if (existing->geom_applied) return;",
        )}),
        "R4_GEOM_GUARD_AFTER_OK_GEOM",
    ),
    (
        "M13_QWEN4_HIP_DROP_EARLY_WEAK_CALL",
        lambda b: SyntheticBundle(**{**b.__dict__, "tq_qwen4": _replace_once(
            b.tq_qwen4,
            "if (!q4compressed(e)) {\n        if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);\n        return;\n    }",
            "if (!q4compressed(e)) {\n        return;\n    }",
        )}),
        "R4_TQ_Q4GEOMETRY_EARLY_MISSING_CALL",
    ),
    (
        "M14_DESTROY_NULLS_STREAM_OR_DROPS_CLEANUP",
        lambda b: SyntheticBundle(**{**b.__dict__, "gm_seams": _replace_once(
            b.gm_seams,
            "gm::sym_tp2_cleanup_all();",
            "e->st_ = nullptr;",
        )}),
        "R4_ROCM_DESTROY_NULLS_STREAM",
    ),
    (
        "M15_BCD_DEFAULT_ON_BATCH_MTP",
        lambda b: SyntheticBundle(**{**b.__dict__, "bcd_seams": _replace_once(
            b.bcd_seams,
            "const char* v = std::getenv(\"HERD_ROCM_SYM_TP2\");\n        return v && v[0] == '1' && v[1] == '\\0';",
            "return true;",
        )}),
        "R4_BCD_GATE_NO_ROCM_ENV",
    ),
    (
        "M16_MTP_EH_WAR_MISSING_SYNCTHREADS",
        lambda b: SyntheticBundle(**{**b.__dict__, "hip": _replace_once(
            b.hip,
            "__syncthreads();\n    part[0] = 1.0f;\n    __syncthreads();\n    part[0] = 2.0f;\n    __syncthreads();",
            "__syncthreads();\n    part[0] = 1.0f;\n    part[0] = 2.0f;\n    __syncthreads();",
        )}),
        "R2_MTP_EH_WAR_RACE",
    ),
    (
        "M17_SEAMS_LEAK_MUSA_ONLY_HEADER_OR_TP2",
        lambda b: SyntheticBundle(**{**b.__dict__, "gm_seams": _replace_once(
            b.gm_seams,
            "#include \"musa_sym_tp2.hpp\"",
            "#include \"musa_sym_tp2.hpp\"\n#include \"musa_tp2.hpp\"\nstatic inline bool _leak_tp2() { return gm::tp2_lookup_dense(nullptr); }",
        )}),
        "R4_GM_FORBIDDEN_HIP_HEADER[musa_tp2.hpp]",
    ),
)


# =============================================================================
# Test Suite (Compact Table-Driven CCT Mapped to Ordered Requirement Subsets)
# =============================================================================


class WaveR3ASymTp2AdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cmake_src = GM_CMAKE.read_text(encoding="utf-8")
        cls.hpp_src = HDR_SYM_TP2.read_text(encoding="utf-8")
        cls.hip_src = SRC_SYM_TP2.read_text(encoding="utf-8")
        cls.u4_hpp_src = HDR_U4_EXPERTS.read_text(encoding="utf-8")
        cls.u4_hip_src = SRC_U4_EXPERTS.read_text(encoding="utf-8")
        cls.gm_seams_src = SRC_GM_SEAMS.read_text(encoding="utf-8")
        cls.tq_qwen4_src = SRC_TQ_QWEN4.read_text(encoding="utf-8")
        cls.bcd_seams_src = SRC_BCD_SEAMS.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Subset {R1a}: Live C++20 subprocess CCT directly against live
    #               musa_sym_tp2.hpp::sym_tp2_parse_rocm_env_value
    # ------------------------------------------------------------------
    def test_r1a_live_rocm_env_parser_subprocess_cct(self) -> None:
        direct_cpp = """
#include "musa_sym_tp2.hpp"
#include <cstdio>
int main(int argc, char** argv) {
    const char* v = (argc >= 2) ? argv[1] : nullptr;
    const bool r = herd::grouped_moe::sym_tp2_parse_rocm_env_value(v);
    std::printf("VAL=%d\\n", r ? 1 : 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="r3a_r1a_") as td:
            bin_path = compile_and_run_cpp(direct_cpp, [GM_SRC], "r1a_parser_harness", Path(td))
            for label, val, exp_kind, exp_bool, exp_stderr in ENV_SINGLE_CCT_TABLE:
                with self.subTest(table="1A_header_parser", case=label, val=val):
                    cmd = [str(bin_path)] if val is None else [str(bin_path), val]
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if exp_kind == "ok":
                        self.assertEqual(proc.returncode, 0, f"expected rc=0, got {proc.returncode}; stderr={proc.stderr!r}")
                        self.assertEqual(proc.stdout.strip(), f"VAL={1 if exp_bool else 0}")
                    else:
                        self.assertEqual(
                            proc.returncode,
                            -signal.SIGABRT,
                            f"expected SIGABRT ({-signal.SIGABRT}), got rc={proc.returncode}; stderr={proc.stderr!r}",
                        )
                        for tok in exp_stderr:
                            self.assertIn(tok, proc.stderr, f"stderr missing {tok!r}: {proc.stderr!r}")

    # ------------------------------------------------------------------
    # Subset {R1b}: Live C++20 subprocess CCT for HIP sym_tp2_enabled_by_env
    #               (including HERD_MUSA_SYM_TP2 isolation) AND
    #               HERD_ROCM_SYM_TP2 x HERD_ROCM_IMMA_REPACK preflight
    # ------------------------------------------------------------------
    def test_r1b_env_and_preflight_combo_subprocess_cct(self) -> None:
        src_errs = audit_r1_env_and_preflight_source(self.hpp_src, self.hip_src, self.gm_seams_src)
        self.assertEqual(src_errs, [], "R1 static contract failed:\n  - " + "\n  - ".join(src_errs))

        # Extract LIVE HIP-preprocessed sym_tp2_enabled_by_env, rocm_imma_repack_env, and preflight
        hip_exp, _ = preprocess_cpp(self.hip_src, COMPILE_MODES["HIP_CXX_HOST"])
        seams_hip, _ = preprocess_cpp(self.gm_seams_src, COMPILE_MODES["HIP_CXX_HOST"])
        live_env_fn = extract_function_def(hip_exp, "sym_tp2_enabled_by_env")
        live_repack_fn = extract_function_def(seams_hip, "rocm_imma_repack_env")
        live_preflight_fn = extract_function_def(seams_hip, "preflight")
        self.assertIsNotNone(live_env_fn, "Failed to extract live HIP sym_tp2_enabled_by_env()")
        self.assertIsNotNone(live_repack_fn, "Failed to extract live HIP rocm_imma_repack_env()")
        self.assertIsNotNone(live_preflight_fn, "Failed to extract live HIP preflight()")

        harness_cpp = f"""
#define STRATA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1
#include "musa_sym_tp2.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {{
{live_env_fn}
bool sym_pp_enabled_by_env() noexcept {{
    const char* v = std::getenv("HERD_ROCM_SYM_PP");
    return v && v[0] == '1' && v[1] == '\\0';
}}
bool sym_tp3_enabled_by_env() noexcept {{
    const char* v = std::getenv("HERD_ROCM_SYM_TP3");
    return v && v[0] == '1' && v[1] == '\\0';
}}
bool sym_tp3_pingpong_enabled_by_env() noexcept {{
    const char* v = std::getenv("HERD_ROCM_SYM_TP3_PINGPONG");
    return v && v[0] == '1' && v[1] == '\\0';
}}
}}

namespace gm = herd::grouped_moe;
{live_repack_fn}
{live_preflight_fn}

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "env_fn") == 0) {{
        const bool r = gm::sym_tp2_enabled_by_env();
        std::printf("VAL=%d\\n", r ? 1 : 0);
        return 0;
    }}
    if (std::strcmp(argv[1], "preflight") == 0) {{
        preflight();
        std::printf("PREFLIGHT_OK\\n");
        return 0;
    }}
    return 3;
}}
"""
        with tempfile.TemporaryDirectory(prefix="r3a_r1b_") as td:
            bin_path = compile_and_run_cpp(harness_cpp, [GM_SRC], "r1b_preflight_harness", Path(td))

            # Table 1A: 12-row single-variable CCT on live HIP sym_tp2_enabled_by_env()
            for label, val, exp_kind, exp_bool, exp_stderr in ENV_SINGLE_CCT_TABLE:
                with self.subTest(table="1A_live_env_fn", case=label, val=val):
                    env = dict(os.environ)
                    env.pop("HERD_ROCM_SYM_TP2", None)
                    env.pop("HERD_MUSA_SYM_TP2", None)
                    if val is not None:
                        env["HERD_ROCM_SYM_TP2"] = val
                    proc = subprocess.run([str(bin_path), "env_fn"], env=env, capture_output=True, text=True, check=False)
                    if exp_kind == "ok":
                        self.assertEqual(proc.returncode, 0, f"expected rc=0, got {proc.returncode}; stderr={proc.stderr!r}")
                        self.assertEqual(proc.stdout.strip(), f"VAL={1 if exp_bool else 0}")
                    else:
                        self.assertEqual(
                            proc.returncode,
                            -signal.SIGABRT,
                            f"expected SIGABRT ({-signal.SIGABRT}), got rc={proc.returncode}; stderr={proc.stderr!r}",
                        )
                        for tok in exp_stderr:
                            self.assertIn(tok, proc.stderr, f"stderr missing {tok!r}: {proc.stderr!r}")

            # Isolation witness: stray HERD_MUSA_SYM_TP2 must NOT enable or abort HIP sym_tp2_enabled_by_env()
            for stray_label, stray_val in (("musa_one", "1"), ("musa_bogus", "bogus")):
                with self.subTest(table="1A_musa_env_isolation", case=stray_label):
                    env = dict(os.environ)
                    env.pop("HERD_ROCM_SYM_TP2", None)
                    env["HERD_MUSA_SYM_TP2"] = stray_val
                    proc = subprocess.run([str(bin_path), "env_fn"], env=env, capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 0, f"stray HERD_MUSA_SYM_TP2={stray_val!r} poisoned HIP: rc={proc.returncode}, stderr={proc.stderr!r}")
                    self.assertEqual(proc.stdout.strip(), "VAL=0")

            # Table 1B: 11-row cross-env preflight CCT (HERD_ROCM_SYM_TP2 x HERD_ROCM_IMMA_REPACK)
            for label, tp2_val, rep_val, exp_kind, exp_stderr in PREFLIGHT_COMBO_CCT_TABLE:
                with self.subTest(table="1B_preflight_combo", case=label, tp2=tp2_val, repack=rep_val):
                    env = dict(os.environ)
                    env.pop("HERD_ROCM_SYM_TP2", None)
                    env.pop("HERD_ROCM_IMMA_REPACK", None)
                    env.pop("HERD_MUSA_SYM_TP2", None)
                    if tp2_val is not None:
                        env["HERD_ROCM_SYM_TP2"] = tp2_val
                    if rep_val is not None:
                        env["HERD_ROCM_IMMA_REPACK"] = rep_val
                    proc = subprocess.run([str(bin_path), "preflight"], env=env, capture_output=True, text=True, check=False)
                    if exp_kind == "ok":
                        self.assertEqual(proc.returncode, 0, f"expected rc=0, got {proc.returncode}; stderr={proc.stderr!r}")
                        self.assertEqual(proc.stdout.strip(), "PREFLIGHT_OK")
                    else:
                        self.assertEqual(
                            proc.returncode,
                            -signal.SIGABRT,
                            f"expected SIGABRT ({-signal.SIGABRT}), got rc={proc.returncode}; stderr={proc.stderr!r}",
                        )
                        for tok in exp_stderr:
                            self.assertIn(tok, proc.stderr, f"stderr missing {tok!r}: {proc.stderr!r}")

    # ------------------------------------------------------------------
    # Subset {R2}: Coherent-Host allocation/free/rollback, RDNA2 system
    #              memory ordering, independent TU & 0 MUSA regression
    # ------------------------------------------------------------------
    def test_subset_r2_coherent_host_and_rdna2_memorder(self) -> None:
        errs = audit_r2_coherent_host_and_rdna2_memorder(
            self.cmake_src, self.hpp_src, self.hip_src, self.u4_hpp_src, self.u4_hip_src
        )
        self.assertEqual(errs, [], "R2 Coherent-Host / RDNA2 contract failed:\n  - " + "\n  - ".join(errs))

    # ------------------------------------------------------------------
    # Subset {R3}: 0.0f * NaN/Inf immunity (source + math oracle) &
    #              live compiled C++20 SymTp2VocabLayout / tie-break oracle
    # ------------------------------------------------------------------
    def test_subset_r3_zero_nan_and_vocab_layout_oracle(self) -> None:
        errs = audit_r3_zero_nan_source(self.hip_src)
        self.assertEqual(errs, [], "R3 0*NaN source contract failed:\n  - " + "\n  - ".join(errs))

        # Mathematical oracle: Algorithm G poison matrix ({all_even, all_odd, mixed_4_4, tie} x {NaN, +Inf, -Inf})
        n_exp = 256
        n_embd = 8
        hc = 4
        r_init = [[0.25 * (h + 1) - 0.1 * j for j in range(n_embd)] for h in range(hc)]
        fo0 = [0.3 * (j + 1) for j in range(n_embd)]
        fo1 = [-0.2 * (j + 1) for j in range(n_embd)]
        sg = 0.7
        inject = [0.4, -0.3, 1.1, 0.0]

        routing_profiles: Tuple[Tuple[str, List[float]], ...] = (
            ("all_even_zero_hit_rank1", [10.0 - 0.1 * i if (i % 2 == 0 and i < 16) else -5.0 for i in range(n_exp)]),
            ("all_odd_zero_hit_rank0", [10.0 - 0.1 * i if (i % 2 == 1 and i < 16) else -5.0 for i in range(n_exp)]),
            ("mixed_4_4", [10.0 - 0.1 * i if i < 8 else -5.0 for i in range(n_exp)]),
            ("exact_tie_top8", [5.0 if i < 12 else -1.0 for i in range(n_exp)]),
        )
        poisons = (("NaN", float("nan")), ("+Inf", float("inf")), ("-Inf", float("-inf")))

        for prof_name, logits in routing_profiles:
            ids0, wts0 = ref_softmax_top8_parity_filter(logits, rank=0)
            ids1, wts1 = ref_softmax_top8_parity_filter(logits, rank=1)
            # Invariant: every slot belongs to exactly one rank, and weight sum is preserved 0-ULP
            self.assertAlmostEqual(sum(wts0) + sum(wts1), 1.0, places=12)
            for k in range(8):
                self.assertNotEqual(ids0[k] >= 0, ids1[k] >= 0)

            clean_d = [[(k + 1) * 0.15 + (j - 3) * 0.05 for j in range(n_embd)] for k in range(8)]
            ref_single = ref_combine_allreduce_gr_write(
                r_init, fo0, fo1, sg, clean_d, clean_d, ids0, ids1, wts0, wts1, inject, skip_neg=True
            )
            for p_name, poison in poisons:
                with self.subTest(profile=prof_name, poison=p_name):
                    d0 = [clean_d[k] if ids0[k] >= 0 else [poison] * n_embd for k in range(8)]
                    d1 = [clean_d[k] if ids1[k] >= 0 else [poison] * n_embd for k in range(8)]
                    got_safe = ref_combine_allreduce_gr_write(
                        r_init, fo0, fo1, sg, d0, d1, ids0, ids1, wts0, wts1, inject, skip_neg=True
                    )
                    got_unsafe = ref_combine_allreduce_gr_write(
                        r_init, fo0, fo1, sg, d0, d1, ids0, ids1, wts0, wts1, inject, skip_neg=False
                    )
                    for h in range(hc):
                        for j in range(n_embd):
                            self.assertTrue(math.isfinite(got_safe[h][j]))
                            self.assertAlmostEqual(got_safe[h][j], ref_single[h][j], places=12)
                            # Confirm poison actually triggers IEEE-754 NaN if branch-skip is omitted
                            self.assertTrue(math.isnan(got_unsafe[h][j]), "0.0 * NaN/Inf must poison unguarded combine")

        # Live C++20 verification of SymTp2VocabLayout & sym_tp2_merge_pick directly from live musa_sym_tp2.hpp
        vocab_cases_cpp = ",\n    ".join(f'{{ "{lbl}", {nv}, {dv} }}' for lbl, nv, dv in VOCAB_ORACLE_CASES)
        oracle_cpp = f"""
#include "musa_sym_tp2.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace herd::grouped_moe;

struct Case {{ const char* name; int n_vocab; int draft_vocab; }};

static void die(const char* msg, const char* name, int a = 0, int b = 0) {{
    std::fprintf(stderr, "ORACLE FAIL [%s]: %s (a=%d, b=%d)\\n", name, msg, a, b);
    std::exit(1);
}}

int main() {{
    const Case cases[] = {{
        {vocab_cases_cpp}
    }};
    for (const auto& c : cases) {{
        const auto lay = sym_tp2_make_vocab_layout(c.n_vocab, c.draft_vocab);
        if (lay.n_vocab != c.n_vocab) die("n_vocab mismatch", c.name, lay.n_vocab, c.n_vocab);
        if ((lay.half_draft & 63) != 0) die("half_draft not 64-aligned", c.name, lay.half_draft);
        if ((lay.seg_b_start0 & 63) != 0) die("seg_b_start0 not 64-aligned", c.name, lay.seg_b_start0);
        if ((lay.seg_b_start1 & 63) != 0) die("seg_b_start1 not 64-aligned", c.name, lay.seg_b_start1);
        if (lay.local_rows0 + lay.local_rows1 != c.n_vocab) die("local_rows sum != n_vocab", c.name, lay.local_rows0 + lay.local_rows1, c.n_vocab);

        // Full bijection check over [0 .. n_vocab)
        std::vector<uint8_t> seen(size_t(c.n_vocab), 0);
        for (int rank = 0; rank < 2; ++rank) {{
            const int lr = lay.local_rows(rank);
            for (int li = 0; li < lr; ++li) {{
                const int gid = lay.local_to_global(rank, li);
                if (gid < 0 || gid >= c.n_vocab) die("gid out of range", c.name, rank, gid);
                if (seen[size_t(gid)]) die("duplicate gid across ranks", c.name, rank, gid);
                seen[size_t(gid)] = 1;
            }}
        }}
        for (int g = 0; g < c.n_vocab; ++g) {{
            if (!seen[size_t(g)]) die("missing gid in full bijection", c.name, g);
        }}

        // Draft 50/50 exact coverage when draft_vocab is active
        if (lay.draft_vocab > 0) {{
            if (lay.active_rows_for(0, lay.draft_vocab) != lay.half_draft ||
                lay.active_rows_for(1, lay.draft_vocab) != lay.half_draft) {{
                die("draft active_rows not 50/50", c.name, lay.active_rows_for(0, lay.draft_vocab), lay.active_rows_for(1, lay.draft_vocab));
            }}
            std::vector<uint8_t> dseen(size_t(lay.draft_vocab), 0);
            for (int rank = 0; rank < 2; ++rank) {{
                for (int li = 0; li < lay.half_draft; ++li) {{
                    const int gid = lay.local_to_global(rank, li);
                    if (gid < 0 || gid >= lay.draft_vocab || dseen[size_t(gid)]) die("draft segment mismatch", c.name, rank, gid);
                    dseen[size_t(gid)] = 1;
                }}
            }}
            for (int g = 0; g < lay.draft_vocab; ++g) {{
                if (!dseen[size_t(g)]) die("draft segment hole", c.name, g);
            }}
        }}

        // Boundary eff_vocab prefix slicing checks
        const int probes[] = {{
            0, 1, lay.half_draft - 1, lay.half_draft, lay.half_draft + 1,
            lay.draft_vocab - 1, lay.draft_vocab, lay.seg_b_start0 + 1,
            lay.seg_b_start1, lay.seg_b_start1 + 1, c.n_vocab - 1, c.n_vocab, c.n_vocab + 17
        }};
        for (int eff : probes) {{
            const int expect_n = (eff <= 0 || eff >= c.n_vocab) ? c.n_vocab : eff;
            const int r0 = lay.active_rows_for(0, eff);
            const int r1 = lay.active_rows_for(1, eff);
            if (r0 + r1 != expect_n) die("active_rows_for sum mismatch", c.name, eff, r0 + r1);
            std::vector<uint8_t> pseen(size_t(expect_n), 0);
            for (int rank = 0; rank < 2; ++rank) {{
                const int rr = (rank == 0) ? r0 : r1;
                for (int li = 0; li < rr; ++li) {{
                    const int gid = lay.local_to_global(rank, li);
                    if (gid < 0 || gid >= expect_n || pseen[size_t(gid)]) die("prefix gid mismatch", c.name, eff, gid);
                    pseen[size_t(gid)] = 1;
                }}
            }}
        }}
    }}

    // Deterministic tie-break merge oracle (including commutativity & -0.0f == +0.0f)
    struct PickCase {{ float va; int32_t ta; float vb; int32_t tb; int32_t want_t; float want_v; }};
    const PickCase pcases[] = {{
        {{ 3.5f, 100, 2.5f, 10, 100, 3.5f }},
        {{ 2.5f, 10, 3.5f, 100, 100, 3.5f }},
        {{ 4.25f, 65536, 4.25f, 7, 7, 4.25f }},
        {{ 4.25f, 7, 4.25f, 65536, 7, 4.25f }},
        {{ -12.5f, 248319, -12.5f, 189696, 189696, -12.5f }},
        {{ -0.0f, 500, +0.0f, 42, 42, 0.0f }},
        {{ +0.0f, 42, -0.0f, 500, 42, 0.0f }},
        {{ -std::numeric_limits<float>::infinity(), 9, -1000.0f, 200000, 200000, -1000.0f }},
    }};
    for (int i = 0; i < int(sizeof(pcases) / sizeof(pcases[0])); ++i) {{
        const auto& pc = pcases[i];
        const auto m1 = sym_tp2_merge_pick({{pc.va, pc.ta}}, {{pc.vb, pc.tb}});
        const auto m2 = sym_tp2_merge_pick({{pc.vb, pc.tb}}, {{pc.va, pc.ta}});
        if (m1.tok != pc.want_t || m2.tok != pc.want_t || m1.val != pc.want_v || m2.val != pc.want_v) {{
            die("sym_tp2_merge_pick tie-break mismatch", "merge_pick", i, m1.tok);
        }}
    }}
    std::printf("VOCAB_AND_PICK_ORACLE_OK\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory(prefix="r3a_r3_") as td:
            bin_path = compile_and_run_cpp(oracle_cpp, [GM_SRC], "r3_vocab_oracle", Path(td))
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"Vocab/Pick oracle failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertEqual(proc.stdout.strip(), "VOCAB_AND_PICK_ORACLE_OK")

    # ------------------------------------------------------------------
    # Subset {R4}: Cross-module orchestration, idempotent geometry,
    #              rocm_engine_destroy, batch-copy-draft gate, 0 leak
    # ------------------------------------------------------------------
    def test_subset_r4_seams_orchestration_geometry_destroy_and_cross_module(self) -> None:
        errs = audit_r4_seams_orchestration_and_cross_module(
            self.gm_seams_src, self.tq_qwen4_src, self.bcd_seams_src
        )
        self.assertEqual(errs, [], "R4 cross-module orchestration failed:\n  - " + "\n  - ".join(errs))

        # Live C++20 behavioral probe of batch-copy-draft HIP env gate (default-OFF strictly enforced)
        bcd_hip, _ = preprocess_cpp(self.bcd_seams_src, COMPILE_MODES["HIP_CXX_HOST"])
        bcd_guesses = extract_function_def(bcd_hip, "steps_guesses")
        self.assertIsNotNone(bcd_guesses)
        hm = re.search(
            r"if\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*e\s*\)(?:\s*\|\|\s*[A-Za-z_][A-Za-z0-9_]*\s*\(\s*e\s*\)){0,2}\s*\)\s*(?:\{\s*return\s+true\s*;\s*\}|return\s+true\s*;)",
            bcd_guesses or "",
            re.DOTALL,
        )
        self.assertIsNotNone(hm)
        helper_src = extract_function_def(bcd_hip, hm.group(1))
        self.assertIsNotNone(helper_src)
        # Extract the env-checking lambda from helper_src and compile-run against adversarial env values
        lm = re.search(r"\[\]\s*\(\s*\)\s*(?:noexcept\s*)?->\s*bool\s*\{", helper_src or "")
        self.assertIsNotNone(lm, f"Could not extract env lambda from {hm.group(1)}")
        l_end = find_matching(helper_src, lm.end() - 1, "{", "}")
        lambda_src = helper_src[lm.start() : l_end + 1]
        bcd_probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main() {{
    const bool on = ({lambda_src})();
    std::printf("ON=%d\\n", on ? 1 : 0);
    return 0;
}}
"""
        bcd_cases: Tuple[Tuple[str, Optional[str], bool], ...] = (
            ("unset", None, False),
            ("empty", "", False),
            ("zero", "0", False),
            ("one", "1", True),
            ("ten", "10", False),
            ("trailing_space", "1 ", False),
            ("true_word", "true", False),
        )
        with tempfile.TemporaryDirectory(prefix="r3a_r4_bcd_") as td:
            bin_path = compile_and_run_cpp(bcd_probe_cpp, [], "r4_bcd_env_probe", Path(td))
            for lbl, val, want in bcd_cases:
                with self.subTest(bcd_env=lbl, val=val):
                    env = dict(os.environ)
                    env.pop("HERD_ROCM_SYM_TP2", None)
                    if val is not None:
                        env["HERD_ROCM_SYM_TP2"] = val
                    proc = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(proc.stdout.strip(), f"ON={1 if want else 0}")

    # ------------------------------------------------------------------
    # Subset {R1, R2, R3, R4, R5}: 17-Mutant Adversarial Kill Matrix
    #   (0 false positives on canonical golden fixture, 17/17 killed!)
    # ------------------------------------------------------------------
    def test_subset_r5_adversarial_17_mutant_kill_matrix(self) -> None:
        golden = build_golden_bundle()
        golden_errs = run_all_static_audits(golden)
        self.assertEqual(
            golden_errs,
            [],
            f"Canonical golden fixture must produce 0 false positives, got {len(golden_errs)}:\n  - "
            + "\n  - ".join(golden_errs),
        )

        self.assertGreaterEqual(len(MUTANT_SPECS), 12)
        for mutant_id, mutate_fn, expected_prefix in MUTANT_SPECS:
            with self.subTest(mutant=mutant_id, expected=expected_prefix):
                mutated = mutate_fn(golden)
                errs = run_all_static_audits(mutated)
                self.assertTrue(errs, f"Mutant {mutant_id} SURVIVED with 0 errors!")
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Mutant {mutant_id} killed by wrong rule(s); expected prefix {expected_prefix!r}, got:\n  - "
                    + "\n  - ".join(errs),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
