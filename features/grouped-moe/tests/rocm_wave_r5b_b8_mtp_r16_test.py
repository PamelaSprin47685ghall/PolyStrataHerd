#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R5-B:
  ROCm Sym-TP2 B=8 --batch-mtp True 16-Row Verify Full-Stack Unlock (2x RX 6800, gfx1030)

Ordered Requirements (N = 5, preserving precedence):
  1. R1_MOE_R16_DEDUP_AND_TP2_SKIP_NEG (`features/grouped-moe/src/imma_u4_experts.hip`)
       - Native 16-row dedup MoE kernels ported from Wave X18-A:
           u4_r16_pack_put, u4_r16_pack_get16,
           imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel,
           imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel,
           imma_launch_moe_dedup_r16.
       - Sym-TP2 zero-fault invariant: BOTH R16 kernels MUST skip non-local experts
         (`if (eid < 0) return;`) STRICTLY BEFORE dereferencing `d_slots_layer[eid]`,
         and under HIP_DEVICE MUST load `d_slots_layer` via `HERD_GLOBAL_PTR` / `HERD_AS_GLOBAL`.
       - `imma_u4_moe_decode` widens `use_dedup` to `n >= 2 && n <= 16` and routes `n in [9..16]`
         to `imma_launch_moe_dedup_r16`, while preserving `inline_has_parity` Poka-Yoke
         (forbidding n != 1 when inline_route has parity_rank >= 0).
       - Anti-regression guard: MUST NOT import Wave X17-B `slc_direct` negative-ROI kernel.
       - Bit-exact Python oracle + live `g++ -std=c++20 -fsanitize=undefined` harness for
         `u4_r16_pack_put` / `u4_r16_pack_get16` across all pos in 0..15 (zero shift UB!).
  2. R2_LMHEAD_AND_SYMMTP_R16_EXT (`imma_u4_experts.hip` + `musa_sym_tp2.{hpp,hip}`)
       - `imma_u3_lmhead_argmax` and `imma_u3_lmhead_block_reduce_launch` widen rows to [1..16]
         (still rejecting rows < 1 or rows > 16), use 2-pass grid.y for rows in [9..16], and
         strictly check `x_need + b_m + b_i + b_s <= scratch_bytes`.
       - `musa_sym_tp2.hpp` widens HIP `SymMtpHPtrs` to `const float* p[8];`, retaining Wave R5-A
         FP16-AR parser and MUSA 0-regression.
       - `musa_sym_tp2.hip` widens `sym_tp2_lmhead_argmax_segmented` to rows <= 16 (and verifies
         `kSymTp2LmMaxRows >= 16` with full `for (int r = 0; r < rows; ++r)`), widens HIP
         `sym_tp2_mtp_eh_concat_ptrs` to m <= 8 with non-null check across `0..m-1`, and retains
         all 6 Wave R5-A FP16 AllReduce kernels.
  3. R3_SEAMS_GR_R16_AND_B8_MTP_ORCH (`features/grouped-moe/src/seams.cpp`)
       - `q4_gr_try_seg_fused` supports n in [9..16] via 2-chunk 8 + (n - 8) split covering
         GR_U4_ASYM and U8 GR, with exact pointer offsets (`r_io`, `block_out`, `prev_inj`,
         `out_mixed`, `out_inj`, and 36-byte/32-elem Q8_1 `out_xq` stride if non-null).
       - `sym_tp2_run_rows_pair` widens to n <= 16 (rejecting n < 1 || n > 16).
       - `sym_tp2_draft_batch_pair`: HIP widens m <= 8 with stack arrays >= 8 (`pos_arr`,
         `turn_arr`, `rows0`, `rows1`) and `h_at` >= 16, keeping `step_i > 0 && m != 1` guard
         and MUSA m <= 4 0-regression.
       - `sym_tp2_bgen_step_pair`: HIP widens `use_mtp` to `active_b.size() <= 8` with
         `seqs/anchors/guesses` >= 8 and `v_seqs/v_toks/v_snap/v_at` >= 16 + `all_room` guard,
         keeping MUSA <= 4 0-regression.
  4. R4_QSA_FP16_AND_GDN_RAW_FP16_R16_FASTPATH
     (`features/turboquant-kv/src/qwen4_hip.cpp` + `features/leapquant-v3/src/seams_qwen4.cpp`)
       - `qwen4_hip.cpp` `q4attn`: `row_sparse` capacity >= 16 (or max(RowCaches::kMax, Fp16RowCaches::kMax))
         with matching bounds guard; `use_fp16_prep_rows` decouples m_slot <= 2 from `Q4IdxSeqs::kMax`
         so n=16 hits `q4_prep_fp16_rows_host_musa` + `attend_fp16_seqs_musa`, while
         `q4_idx_store_pool_seqs` STRICTLY remains guarded by `n <= Q4IdxSeqs::kMax` (no stack OOB!).
       - `seams_qwen4.cpp`: when `e->rows_of_ && raw_fp16 && packed_proj && n > SeqStates::kMax && n <= 16`,
         chunks strictly on sequence boundaries (never splitting a 2-row sequence!), rebases local
         `first[k] = i - row0`, offsets `qkv_gate_`, `beta_alpha_`, `qkv_`, `alpha_`, `beta_`,
         `gated_` (and `raw_wo_q8` if non-null) by `row0`, reuses `leap_q4_gdn_raw_fp16_step_seqs_fused`
         + `musa_gdn_skip_wo_q8`, and executes a single 16-row `e->lin(b.wo, ...)`.
  5. R5_ADVERSARIAL_MUTANT_KILL_MATRIX
       - 4-mode preprocessor balance across all 6 target files.
       - 0 false positives on canonical golden fixtures.
       - 20/20 targeted single-fault adversarial mutants killed by exact rule prefix.

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Row count axis      : {0, 1, 2, 4, 8, 9, 12, 16, 17}
  - Sequence shape axis : {[2]*8, [2,2,2,1,2], [1]*9, [2,1,2,1,2,1,2], [1,2,2,2,2,2,2,2]}
  - TP2 parity axis     : eid in {-1, 0, 1, 254, 255} x inline_parity {-1, 0, 1}
  - Packing slot axis   : pos in 0..15 x val in {0, 1, 7, 15, 63, 127, 255} (straddling 7->8)

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r5b_b8_mtp_r16_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
TQ_SRC = REPO_ROOT / "features" / "turboquant-kv" / "src"
LEAP_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"

SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
HDR_SYM_TP2 = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
SRC_GM_SEAMS = GM_SRC / "seams.cpp"
SRC_QSA_HIP = TQ_SRC / "qwen4_hip.cpp"
SRC_GDN_SEAMS = LEAP_SRC / "seams_qwen4.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_MOE_R16_DEDUP_AND_TP2_SKIP_NEG",
    "R2_LMHEAD_AND_SYMMTP_R16_EXT",
    "R3_SEAMS_GR_R16_AND_B8_MTP_ORCH",
    "R4_QSA_FP16_AND_GDN_RAW_FP16_R16_FASTPATH",
    "R5_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

R5A_FP16_AR_KERNELS: Tuple[str, ...] = (
    "sym_tp2_allreduce_1cta_fp16_kernel",
    "sym_tp2_ar_push_fp16_kernel",
    "sym_tp2_ar_add_fp16_kernel",
    "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
    "sym_tp2_moe_combine_push_fp16_kernel",
    "sym_tp2_ar_gr_write_fp16_kernel",
)


# ---------------------------------------------------------------------------
# Comment stripper & 4-mode C++ conditional preprocessor (strict balance)
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"//.*", "", expr).strip()
    s = re.sub(r"/\*.*?\*/", "", s)
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_conditional(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    local_defs = dict(defs)
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, branch_taken, cur_active)
    errors: List[str] = []
    lines = src.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        line = raw
        while line.rstrip().endswith("\\") and idx + 1 < len(lines):
            idx += 1
            line = line.rstrip()[:-1] + " " + lines[idx].lstrip()
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)", stripped)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = stack[-1][2] if stack else True
                if kw == "ifdef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = parent_active and (name in local_defs)
                    stack.append((parent_active, cond, cond))
                elif kw == "ifndef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = parent_active and (name not in local_defs)
                    stack.append((parent_active, cond, cond))
                elif kw == "if":
                    cond = parent_active and _eval_pp_expr(rest, local_defs)
                    stack.append((parent_active, cond, cond))
                elif kw == "elif":
                    if not stack:
                        errors.append(f"PP_UNBALANCED_ELIF@L{idx + 1}")
                    else:
                        p_act, taken, _ = stack.pop()
                        cond = p_act and (not taken) and _eval_pp_expr(rest, local_defs)
                        stack.append((p_act, taken or cond, cond))
                elif kw == "else":
                    if not stack:
                        errors.append(f"PP_UNBALANCED_ELSE@L{idx + 1}")
                    else:
                        p_act, taken, _ = stack.pop()
                        cond = p_act and (not taken)
                        stack.append((p_act, True, cond))
                elif kw == "endif":
                    if not stack:
                        errors.append(f"PP_UNBALANCED_ENDIF@L{idx + 1}")
                    else:
                        stack.pop()
                elif kw == "define" and parent_active:
                    dm = re.match(r"([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    if dm:
                        dname, dval = dm.group(1), (dm.group(2) or "1").strip()
                        if "(" not in rest.split()[0]:
                            try:
                                local_defs[dname] = int(dval, 0)
                            except ValueError:
                                local_defs[dname] = 1
                    out.append(line)
                elif kw == "undef" and parent_active:
                    uname = rest.split()[0] if rest.split() else ""
                    local_defs.pop(uname, None)
                    out.append(line)
                else:
                    if parent_active:
                        out.append(line)
                idx += 1
                continue
        if not stack or stack[-1][2]:
            out.append(line)
        idx += 1
    if stack:
        errors.append(f"PP_UNCLOSED_IF(depth={len(stack)})")
    return "\n".join(out), errors


def extract_balanced(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> Optional[str]:
    if open_pos < 0 or open_pos >= len(text) or text[open_pos] != open_ch:
        return None
    depth = 0
    for i in range(open_pos, len(text)):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_pos : i + 1]
    return None


def extract_function_def(text: str, name: str, occurrence: int = 0) -> Optional[str]:
    clean = strip_comments(text)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    found = 0
    for m in pat.finditer(clean):
        ls = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[ls : m.start()].strip()
        prefix_clean = re.sub(r"__attribute__\s*\(\([^)]*\)\)", "", prefix)
        prefix_clean = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", prefix_clean)
        prefix_no_scope = prefix_clean.replace("::", "")
        if any(tok in prefix_no_scope for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
            continue
        paren = extract_balanced(clean, m.end() - 1, "(", ")")
        if paren is None:
            continue
        pos = m.end() - 1 + len(paren)
        tail_m = re.match(r"(?:\s*(?:const|noexcept|override|final|__restrict__|->\s*[^\{;]+))*", clean[pos:])
        if tail_m:
            pos += tail_m.end()
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
        if pos < len(clean) and clean[pos] == "{":
            body = extract_balanced(clean, pos, "{", "}")
            if body is not None:
                if found == occurrence:
                    return clean[ls : pos + len(body)]
                found += 1
    return None


def extract_struct_def(text: str, name: str) -> Optional[str]:
    clean = strip_comments(text)
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", clean)
    if not m:
        return None
    brace = clean.find("{", m.start())
    body = extract_balanced(clean, brace, "{", "}")
    if body is None:
        return None
    return clean[m.start() : brace + len(body)]


def resolve_int_const(body: str, expr: str) -> Optional[int]:
    e = expr.strip()
    if re.fullmatch(r"\d+[uUlL]*", e):
        return int(re.sub(r"[uUlL]+$", "", e))
    # Support simple `2 * K` or `K * 2`
    mul = re.fullmatch(r"(\d+)\s*\*\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*\*\s*(\d+)", e)
    if mul:
        if mul.group(1) and mul.group(2):
            v = resolve_int_const(body, mul.group(2))
            return int(mul.group(1)) * v if v is not None else None
        if mul.group(3) and mul.group(4):
            v = resolve_int_const(body, mul.group(3))
            return v * int(mul.group(4)) if v is not None else None
    # Resolve `constexpr int K = N;` or `const int K = N;`
    cm = re.search(
        rf"\b(?:static\s+)?(?:constexpr|const)\s+(?:int|size_t|unsigned|int32_t)\s+{re.escape(e)}\s*=\s*([^;]+);",
        body,
    )
    if cm:
        return resolve_int_const(body, cm.group(1))
    return None


def resolve_array_cap(body: str, var_name: str) -> Optional[int]:
    m = re.search(rf"\b{re.escape(var_name)}\s*\[\s*([^\]]+)\s*\]", body)
    if not m:
        return None
    return resolve_int_const(body, m.group(1))


# ---------------------------------------------------------------------------
# Mathematical & Algorithmic Oracles (Algorithm G)
# ---------------------------------------------------------------------------
def oracle_u4_r16_pack_put(lo: int, hi: int, pos: int, val: int) -> Tuple[int, int]:
    """Exact bit-level specification for 16-slot 8-bit packing into (uint64_t lo, uint64_t hi)."""
    assert 0 <= pos < 16, f"pos out of range: {pos}"
    byte_v = val & 0xFF
    mask64 = (1 << 64) - 1
    if pos < 8:
        lo = (lo | (byte_v << (pos * 8))) & mask64
    else:
        hi = (hi | (byte_v << ((pos - 8) * 8))) & mask64
    return lo, hi


def oracle_u4_r16_pack_get16(lo: int, hi: int, off: int) -> int:
    """Exact bit-level specification for even-offset 2-byte extraction (never straddles 64-bit split)."""
    assert off in (0, 2, 4, 6, 8, 10, 12, 14), f"off must be even in 0..14, got {off}"
    if off < 8:
        return (lo >> (off * 8)) & 0xFFFF
    return (hi >> ((off - 8) * 8)) & 0xFFFF


def oracle_gdn_seq_boundary_chunker(seq_rows: Sequence[int], k_max_rows: int = 8, k_max_seqs: int = 8) -> List[Tuple[int, int, List[Tuple[int, int]]]]:
    """
    Reference sequence-boundary chunker for GDN n in [9..16].
    Input: list of row counts per sequence (each 1 or 2).
    Output: list of (row0, chunk_rows, [(local_first, rows), ...]).
    Guarantees:
      - Never splits a 2-row sequence across chunks!
      - Each chunk has 1 <= chunk_rows <= k_max_rows and 1 <= len(entries) <= k_max_seqs.
      - Local `first` offsets are rebased to 0 inside each chunk (`first[0] == 0`).
      - Union of global ranges partitions [0, sum(seq_rows)) exactly.
    """
    # Expand into per-row seq ids matching Engine::Row layout
    rows_of: List[int] = []
    for s_idx, cnt in enumerate(seq_rows):
        rows_of.extend([s_idx] * cnt)
    n = len(rows_of)
    chunks: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    i = 0
    while i < n:
        row0 = i
        chunk_rows = 0
        entries: List[Tuple[int, int]] = []
        while i < n and len(entries) < k_max_seqs:
            seq = rows_of[i]
            m = 2 if (i + 1 < n and rows_of[i + 1] == seq) else 1
            if chunk_rows > 0 and chunk_rows + m > k_max_rows:
                break
            entries.append((i - row0, m))
            chunk_rows += m
            i += m
        chunks.append((row0, chunk_rows, entries))
    return chunks


def oracle_lmhead_scratch_bytes(rows: int, local_eff: int, n_in: int = 2048) -> Tuple[int, int]:
    """Exact byte accounting for imma_u3_lmhead_block_reduce_launch."""
    def align16(x: int) -> int:
        return (x + 15) & ~15

    # imma_compact_x_bytes: packed uint32 (n_in/4 * 4 = n_in) + scales (n_in/256 * 4) + sums (n_in/256 * 4)
    x_u32 = align16(rows * n_in)
    x_sc = align16(rows * (n_in // 256) * 4)
    x_su = align16(rows * (n_in // 256) * 4)
    x_need = x_u32 + x_sc + x_su
    blocks = (local_eff + 63) // 64
    b_m = align16(rows * blocks * 4)
    b_i = align16(rows * blocks * 4)
    b_s = align16(rows * blocks * 4)
    return x_need + b_m + b_i + b_s, blocks


# ---------------------------------------------------------------------------
# Pure Contract Auditors (run both on real files and synthetic golden/mutants)
# ---------------------------------------------------------------------------
def audit_r1_moe_r16(u4_exp_src: str) -> List[str]:
    errs: List[str] = []
    for mode_name, defs in MODES.items():
        _, pp_errs = preprocess_conditional(u4_exp_src, defs)
        if pp_errs:
            errs.append(f"R1_U4_EXP_PP_ERR[{mode_name}]: {pp_errs}")

    hip_dev, _ = preprocess_conditional(u4_exp_src, MODES["HIP_DEVICE"])
    musa_dev, _ = preprocess_conditional(u4_exp_src, MODES["MUSA_DEVICE"])

    # Anti-regression: Wave X17-B slc_direct MUST NOT be imported.
    if "imma_u4_c64_perhead128_256cta_slc_rN_kernel" in hip_dev:
        errs.append("R1_X17B_SLC_DIRECT_FORBIDDEN: negative-ROI Wave X17-B slc_direct kernel must not be imported")

    # 1. u4_r16_pack_put / u4_r16_pack_get16
    put_fn = extract_function_def(hip_dev, "u4_r16_pack_put")
    get_fn = extract_function_def(hip_dev, "u4_r16_pack_get16")
    if not put_fn:
        errs.append("R1_PACK_PUT_MISSING: u4_r16_pack_put missing under HIP_DEVICE")
    else:
        if not re.search(r"\(\s*pos\s*-\s*8\s*\)\s*\*\s*8", put_fn):
            errs.append("R1_PACK_PUT_SHIFT_UB: u4_r16_pack_put missing `(pos - 8) * 8` guard for hi 64-bit half")
        if "lo |=" not in put_fn or "hi |=" not in put_fn:
            errs.append("R1_PACK_PUT_INCOMPLETE: u4_r16_pack_put must populate both lo and hi")

    if not get_fn:
        errs.append("R1_PACK_GET16_MISSING: u4_r16_pack_get16 missing under HIP_DEVICE")
    else:
        if not re.search(r"\(\s*off\s*-\s*8\s*\)\s*\*\s*8", get_fn):
            errs.append("R1_PACK_GET16_SHIFT_UB: u4_r16_pack_get16 missing `(off - 8) * 8` guard for hi 64-bit half")
        if "0xFFFF" not in get_fn and "0xffff" not in get_fn:
            errs.append("R1_PACK_GET16_MASK_MISSING: u4_r16_pack_get16 must mask 16-bit pair with 0xFFFFu")

    # 2. Both R16 dedup kernels: Sym-TP2 eid < 0 guard BEFORE d_slots_layer[eid], plus HERD_GLOBAL_PTR on HIP
    for kname, tag in (
        ("imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel", "GU_R16"),
        ("imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel", "DOWN_R16"),
    ):
        kfn_hip = extract_function_def(hip_dev, kname)
        if not kfn_hip:
            errs.append(f"R1_{tag}_MISSING_HIP: {kname} missing under HIP_DEVICE")
            continue
        kfn_musa = extract_function_def(musa_dev, kname)
        if not kfn_musa:
            errs.append(f"R1_{tag}_MISSING_MUSA: {kname} missing under MUSA_DEVICE")

        m_neg = re.search(r"\bif\s*\(\s*eid\s*<\s*0\s*\)\s*(?:\{\s*)?return\s*;", kfn_hip)
        m_deref = re.search(
            r"(?:\bd_slots_layer\s*\[\s*eid\s*\]|(?:HERD_GLOBAL_PTR|HERD_AS_GLOBAL)[^;\n]*d_slots_layer[^;\n]*\[\s*eid\s*\]|\b\w*slots\w*\s*\[\s*eid\s*\])",
            kfn_hip,
        )
        if not m_neg:
            errs.append(f"R1_{tag}_NO_EID_NEG_GUARD: {kname} missing `if (eid < 0) return;` (Sym-TP2 GPU page fault!)")
        if not m_deref:
            errs.append(f"R1_{tag}_NO_SLOTS_DEREF: {kname} missing d_slots_layer[eid] lookup")
        elif m_neg and m_neg.start() > m_deref.start():
            errs.append(f"R1_{tag}_EID_NEG_AFTER_DEREF: {kname} checks `eid < 0` AFTER dereferencing d_slots_layer[eid]")

        if "HERD_GLOBAL_PTR" not in kfn_hip and "HERD_AS_GLOBAL" not in kfn_hip:
            errs.append(f"R1_{tag}_NO_GLOBAL_PTR_HIP: {kname} must use HERD_GLOBAL_PTR/HERD_AS_GLOBAL under HIP_DEVICE")
        if "u4_r16_pack_put" not in kfn_hip or "u4_r16_pack_get16" not in kfn_hip:
            errs.append(f"R1_{tag}_NO_R16_PACK_HELPERS: {kname} must use u4_r16_pack_put/get16")

    # 3. imma_launch_moe_dedup_r16 launcher
    lfn = extract_function_def(hip_dev, "imma_launch_moe_dedup_r16")
    if not lfn:
        errs.append("R1_LAUNCH_R16_MISSING: imma_launch_moe_dedup_r16 missing under HIP_DEVICE")
    else:
        if "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel" not in lfn:
            errs.append("R1_LAUNCH_R16_NO_GU: imma_launch_moe_dedup_r16 does not launch R16 GU kernel")
        if "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel" not in lfn:
            errs.append("R1_LAUNCH_R16_NO_DOWN: imma_launch_moe_dedup_r16 does not launch R16 Down kernel")

    # 4. imma_u4_moe_decode dispatch + Poka-Yoke preservation
    dfn = extract_function_def(hip_dev, "imma_u4_moe_decode")
    if not dfn:
        errs.append("R1_MOE_DECODE_MISSING: imma_u4_moe_decode missing under HIP_DEVICE")
    else:
        m_dedup = re.search(r"const\s+bool\s+use_dedup\s*=\s*([^;]+);", dfn)
        if not m_dedup:
            errs.append("R1_MOE_DECODE_NO_USE_DEDUP: use_dedup missing in imma_u4_moe_decode")
        else:
            expr = m_dedup.group(1)
            if not re.search(r"\bn\s*<=\s*16\b", expr):
                errs.append("R1_MOE_DECODE_DEDUP_NOT_16: use_dedup must widen to `n <= 16`")
        if "imma_launch_moe_dedup_r16" not in dfn:
            errs.append("R1_MOE_DECODE_NO_R16_CALL: imma_u4_moe_decode does not route n in [9..16] to imma_launch_moe_dedup_r16")
        # Poka-Yoke: inline_has_parity must still fail-closed on n != 1 || info.is_u3
        has_parity_guard = bool(
            re.search(
                r"\bif\s*\(\s*inline_has_parity\s*&&\s*\(\s*(?:n\s*!=\s*1|info\.is_u3)\s*\|\|\s*(?:info\.is_u3|n\s*!=\s*1)\s*\)\s*\)\s*return\s+false\s*;",
                dfn,
            )
        )
        if not has_parity_guard:
            errs.append("R1_MOE_DECODE_LOST_PARITY_POKA_YOKE: imma_u4_moe_decode lost `if (inline_has_parity && (n != 1 || info.is_u3)) return false;`")
    return errs


def audit_r2_lmhead_and_sym_tp2(u4_exp_src: str, sym_hpp_src: str, sym_hip_src: str) -> List[str]:
    errs: List[str] = []
    for fname, src in (("musa_sym_tp2.hpp", sym_hpp_src), ("musa_sym_tp2.hip", sym_hip_src)):
        for mode_name, defs in MODES.items():
            _, pp_errs = preprocess_conditional(src, defs)
            if pp_errs:
                errs.append(f"R2_PP_ERR[{fname}:{mode_name}]: {pp_errs}")

    u4_hip, _ = preprocess_conditional(u4_exp_src, MODES["HIP_DEVICE"])
    hpp_hip, _ = preprocess_conditional(sym_hpp_src, MODES["HIP_CXX_HOST"])
    hpp_hip_dev, _ = preprocess_conditional(sym_hpp_src, MODES["HIP_DEVICE"])
    hpp_musa, _ = preprocess_conditional(sym_hpp_src, MODES["MUSA_DEVICE"])
    hip_dev, _ = preprocess_conditional(sym_hip_src, MODES["HIP_DEVICE"])
    hip_musa, _ = preprocess_conditional(sym_hip_src, MODES["MUSA_DEVICE"])

    # 1. imma_u3_lmhead_argmax: rows <= 16 + reject rows < 1 || rows > 16
    lm_fn = extract_function_def(u4_hip, "imma_u3_lmhead_argmax")
    if not lm_fn:
        errs.append("R2_U3_LMHEAD_ARGMAX_MISSING: imma_u3_lmhead_argmax missing under HIP_DEVICE")
    else:
        if not re.search(r"\brows\s*<\s*1\s*\|\|\s*rows\s*>\s*16\b", lm_fn):
            errs.append("R2_U3_LMHEAD_ARGMAX_CAP_NOT_16: imma_u3_lmhead_argmax must check `rows < 1 || rows > 16`")

    # 2. imma_u3_lmhead_block_reduce_launch: rows <= 16, 2-pass grid.y for rows in [9..16], scratch check
    br_fn = extract_function_def(u4_hip, "imma_u3_lmhead_block_reduce_launch")
    if not br_fn:
        errs.append("R2_LMHEAD_BLOCK_LAUNCH_MISSING: imma_u3_lmhead_block_reduce_launch missing under HIP_DEVICE")
    else:
        if not re.search(r"\brows\s*<\s*1\s*\|\|\s*rows\s*>\s*16\b", br_fn):
            errs.append("R2_LMHEAD_BLOCK_LAUNCH_CAP_NOT_16: imma_u3_lmhead_block_reduce_launch must check `rows < 1 || rows > 16`")
        if not re.search(r"x_need\s*\+\s*b_m\s*\+\s*b_i\s*\+\s*b_s\s*>\s*scratch_bytes", br_fn):
            errs.append("R2_LMHEAD_BLOCK_LAUNCH_NO_SCRATCH_CHECK: missing `x_need + b_m + b_i + b_s > scratch_bytes` guard")
        has_r8_2pass = bool(
            re.search(r"imma_u3_g256_dense_r8_argmax_kernel\s*<<<[^>]*\(\s*rows\s*\+\s*7\s*\)\s*/\s*8", br_fn)
        )
        has_r4_4pass = bool(
            re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*,\s*false\s*>\s*<<<[^>]*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4", br_fn)
        )
        if not (has_r8_2pass or has_r4_4pass):
            errs.append("R2_LMHEAD_BLOCK_LAUNCH_NO_R16_GRIDY: missing grid.y multi-pass launch for rows in [9..16]")

    # 3. musa_sym_tp2.hpp: HIP SymMtpHPtrs::p[8] + R5-A parser + MUSA preservation
    for mode_tag, htxt in (("HIP_CXX_HOST", hpp_hip), ("HIP_DEVICE", hpp_hip_dev)):
        st = extract_struct_def(htxt, "SymMtpHPtrs")
        if not st:
            errs.append(f"R2_SYMMTP_HPTRS_MISSING[{mode_tag}]: struct SymMtpHPtrs missing")
        else:
            cap = resolve_array_cap(st, "p")
            if cap is None or cap < 8:
                errs.append(f"R2_SYMMTP_HPTRS_CAP_LT_8[{mode_tag}]: SymMtpHPtrs::p must have capacity >= 8 (got {cap})")
        if "sym_tp2_parse_rocm_ar_fp16_env_value" not in htxt:
            errs.append(f"R2_R5A_PARSER_LOST[{mode_tag}]: sym_tp2_parse_rocm_ar_fp16_env_value missing from musa_sym_tp2.hpp")
    if "sym_tp2_parse_env_value" not in hpp_musa:
        errs.append("R2_MUSA_HPP_REGRESSION: sym_tp2_parse_env_value missing under MUSA_DEVICE")

    # 4. musa_sym_tp2.hip: lmhead rows <= 16, mtp_eh_concat m <= 8 + non-null loop, R5-A FP16 AR intact
    m_max = re.search(r"\bkSymTp2LmMaxRows\s*=\s*(\d+)", hip_dev)
    if not m_max or int(m_max.group(1)) < 16:
        errs.append("R2_LM_MAX_ROWS_LT_16: kSymTp2LmMaxRows must be >= 16")

    seg_fn = extract_function_def(hip_dev, "sym_tp2_lmhead_argmax_segmented")
    if not seg_fn:
        errs.append("R2_LMHEAD_SEGMENTED_MISSING: sym_tp2_lmhead_argmax_segmented missing under HIP_DEVICE")
    else:
        if not re.search(r"\brows\s*<\s*1\s*\|\|\s*rows\s*>\s*16\b", seg_fn):
            errs.append("R2_LMHEAD_SEGMENTED_CAP_NOT_16: sym_tp2_lmhead_argmax_segmented must check `rows < 1 || rows > 16`")

    seg_musa = extract_function_def(hip_musa, "sym_tp2_lmhead_argmax_segmented")
    if not seg_musa:
        errs.append("R2_LMHEAD_SEGMENTED_MISSING_MUSA: sym_tp2_lmhead_argmax_segmented missing under MUSA_DEVICE")

    red_fn = extract_function_def(hip_dev, "sym_tp2_lmhead_reduce_bar2_merge_kernel")
    if not red_fn or not re.search(r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*rows\s*;\s*\+\+r\s*\)", red_fn):
        errs.append("R2_LMHEAD_REDUCE_LOOP_INVALID: sym_tp2_lmhead_reduce_bar2_merge_kernel must loop `for (int r = 0; r < rows; ++r)`")

    eh_fn = extract_function_def(hip_dev, "sym_tp2_mtp_eh_concat_ptrs")
    if not eh_fn:
        errs.append("R2_MTP_EH_CONCAT_MISSING: sym_tp2_mtp_eh_concat_ptrs missing under HIP_DEVICE")
    else:
        if not re.search(r"\bm\s*<\s*1\s*\|\|\s*m\s*>\s*8\b", eh_fn):
            errs.append("R2_MTP_EH_CONCAT_CAP_NOT_8: sym_tp2_mtp_eh_concat_ptrs must check `m < 1 || m > 8`")
        if not re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*m\s*;\s*\+\+k\s*\)\s*(?:\{\s*)?if\s*\(\s*!h_ptrs\.p\s*\[\s*k\s*\]\s*\)\s*return\s+false\s*;", eh_fn):
            errs.append("R2_MTP_EH_CONCAT_NO_NULL_CHECK: sym_tp2_mtp_eh_concat_ptrs must validate h_ptrs.p[0..m-1] non-null")

    for kname in R5A_FP16_AR_KERNELS:
        if kname not in hip_dev:
            errs.append(f"R2_R5A_FP16_AR_LOST[{kname}]: Wave R5-A kernel {kname} missing from musa_sym_tp2.hip")

    return errs


def audit_r3_seams_gr_and_b8_mtp(seams_src: str) -> List[str]:
    errs: List[str] = []
    for mode_name, defs in MODES.items():
        _, pp_errs = preprocess_conditional(seams_src, defs)
        if pp_errs:
            errs.append(f"R3_SEAMS_PP_ERR[{mode_name}]: {pp_errs}")

    hip_host, _ = preprocess_conditional(seams_src, MODES["HIP_CXX_HOST"])
    musa_dev, _ = preprocess_conditional(seams_src, MODES["MUSA_DEVICE"])

    # 1. q4_gr_try_seg_fused: 2-chunk 8 + (n - 8) for n in [9..16]
    gr_fn = extract_function_def(hip_host, "q4_gr_try_seg_fused")
    if not gr_fn:
        errs.append("R3_GR_TRY_SEG_MISSING: q4_gr_try_seg_fused missing under HIP_CXX_HOST")
    else:
        has_r16_cond = bool(
            re.search(r"\bn\s*>\s*8\s*&&\s*n\s*<=\s*16\b", gr_fn)
            or re.search(r"\bn\s*>=\s*9\s*&&\s*n\s*<=\s*16\b", gr_fn)
        )
        if not has_r16_cond:
            errs.append("R3_GR_R16_NO_DISPATCH: q4_gr_try_seg_fused missing n in [9..16] 2-chunk split")
        else:
            # Verify exact pointer offsets for chunk 2 (supports direct expr or precomputed stride vars,
            # while rejecting bare un-offset pointers like `r_io,` or `out_mixed,`)
            m_r16 = re.search(r"\bif\s*\([^)]*(?:n\s*>\s*8|n\s*>=\s*9)[^)]*n\s*<=\s*16[^)]*\)\s*\{", gr_fn)
            r16_blk = extract_balanced(gr_fn, m_r16.end() - 1, "{", "}") if m_r16 else gr_fn
            r16_blk = r16_blk or gr_fn
            has_r_off = bool(
                re.search(r"r_io\s*\+", r16_blk)
                and (re.search(r"e->hc_", r16_blk) or re.search(r"hc_dim|hc_stride|r_stride", r16_blk))
                and re.search(r"e->n_embd_|hc_dim", r16_blk)
            )
            has_mixed_off = bool(
                re.search(r"out_mixed\s*\+", r16_blk) and re.search(r"e->n_embd_", r16_blk)
            )
            has_inj_off = bool(
                re.search(r"out_inj\s*\+", r16_blk) and re.search(r"e->hc_", r16_blk)
            )
            has_blk_off = bool(
                re.search(r"block_out\s*\+", r16_blk) and re.search(r"e->n_embd_", r16_blk)
            )
            has_pinj_off = bool(
                re.search(r"prev_inj\s*\+", r16_blk) and re.search(r"e->hc_", r16_blk)
            )
            if not has_r_off:
                errs.append("R3_GR_R16_BAD_RIO_OFFSET: q4_gr_try_seg_fused 2-chunk missing r_io + (8|r0)*hc*n_embd offset")
            if not has_mixed_off:
                errs.append("R3_GR_R16_BAD_MIXED_OFFSET: q4_gr_try_seg_fused 2-chunk missing out_mixed + (8|r0)*n_embd offset")
            if not has_inj_off:
                errs.append("R3_GR_R16_BAD_INJ_OFFSET: q4_gr_try_seg_fused 2-chunk missing out_inj + (8|r0)*hc offset")
            if not has_blk_off:
                errs.append("R3_GR_R16_BAD_BLOCK_OUT_OFFSET: q4_gr_try_seg_fused 2-chunk missing block_out + (8|r0)*n_embd offset")
            if not has_pinj_off:
                errs.append("R3_GR_R16_BAD_PREV_INJ_OFFSET: q4_gr_try_seg_fused 2-chunk missing prev_inj + (8|r0)*hc offset")
            # out_xq must either offset in 36-byte Q8_1 blocks (or disallow non-null out_xq on 2-chunk / pass nullptr & quantize full n at end)
            bad_xq_float_offset = bool(re.search(r"reinterpret_cast\s*<\s*float\s*\*\s*>\s*\(\s*out_xq\s*\)\s*\+", gr_fn))
            if bad_xq_float_offset:
                errs.append("R3_GR_R16_CORRUPT_XQ_OFFSET: out_xq must never be offset as float* (Q8_1 is 36 B / 32 elems)")

    # 2. sym_tp2_run_rows_pair: n <= 16 (supports literal `16` or constexpr local `kMaxSymTp2Rows = 16`)
    rr_fn = extract_function_def(hip_host, "sym_tp2_run_rows_pair")
    if not rr_fn:
        errs.append("R3_RUN_ROWS_MISSING: sym_tp2_run_rows_pair missing under HIP_CXX_HOST")
    else:
        m_rr = re.search(r"\bn\s*<\s*1\s*\|\|\s*n\s*>\s*(\w+)", rr_fn)
        rr_cap = resolve_int_const(rr_fn, m_rr.group(1)) if m_rr else None
        if rr_cap != 16:
            errs.append(f"R3_RUN_ROWS_CAP_NOT_16: sym_tp2_run_rows_pair must widen to `n < 1 || n > 16` (got {rr_cap})")

    # 3. sym_tp2_draft_batch_pair: HIP m <= 8, stack arrays >= 8 / h_at >= 16; MUSA m <= 4
    db_hip = extract_function_def(hip_host, "sym_tp2_draft_batch_pair")
    if not db_hip:
        errs.append("R3_DRAFT_BATCH_MISSING_HIP: sym_tp2_draft_batch_pair missing under HIP_CXX_HOST")
    else:
        m_cap = re.search(r"\bm\s*>\s*(\w+)", db_hip)
        cap_v = resolve_int_const(db_hip, m_cap.group(1)) if m_cap else None
        if cap_v != 8:
            errs.append(f"R3_DRAFT_BATCH_HIP_CAP_NOT_8: sym_tp2_draft_batch_pair HIP max m must be 8 (got {cap_v})")
        for arr_name, min_cap in (
            ("pos_arr", 8),
            ("turn_arr", 8),
            ("rows0", 8),
            ("rows1", 8),
            ("h_at", 16),
        ):
            ac = resolve_array_cap(db_hip, arr_name)
            if ac is None or ac < min_cap:
                errs.append(f"R3_DRAFT_BATCH_STACK_TOO_SMALL[{arr_name}]: {arr_name} capacity must be >= {min_cap} (got {ac})")
        if not re.search(r"\bif\s*\(\s*step_i\s*>\s*0\s*&&\s*m\s*!=\s*1\s*\)\s*return\s+false\s*;", db_hip):
            errs.append("R3_DRAFT_BATCH_LOST_STEPI_GUARD: sym_tp2_draft_batch_pair lost `if (step_i > 0 && m != 1) return false;`")

    db_musa = extract_function_def(musa_dev, "sym_tp2_draft_batch_pair")
    if not db_musa:
        errs.append("R3_DRAFT_BATCH_MISSING_MUSA: sym_tp2_draft_batch_pair missing under MUSA_DEVICE")
    else:
        m_cap_m = re.search(r"\bm\s*>\s*(\w+)", db_musa)
        cap_vm = resolve_int_const(db_musa, m_cap_m.group(1)) if m_cap_m else None
        if cap_vm != 4:
            errs.append(f"R3_DRAFT_BATCH_MUSA_REGRESSION: MUSA sym_tp2_draft_batch_pair max m must remain 4 (got {cap_vm})")

    # 4. sym_tp2_bgen_step_pair: HIP use_mtp <= 8 + arrays >= 8/16 + all_room; MUSA <= 4
    bg_hip = extract_function_def(hip_host, "sym_tp2_bgen_step_pair")
    if not bg_hip:
        errs.append("R3_BGEN_STEP_MISSING_HIP: sym_tp2_bgen_step_pair missing under HIP_CXX_HOST")
    else:
        m_um = re.search(r"active_b\.size\(\)\s*<=\s*(?:size_t\s*\(\s*)?(\w+)\s*\)?", bg_hip)
        um_v = resolve_int_const(bg_hip, m_um.group(1)) if m_um else None
        if um_v != 8:
            errs.append(f"R3_BGEN_USE_MTP_HIP_NOT_8: sym_tp2_bgen_step_pair HIP use_mtp max active_b must be 8 (got {um_v})")
        # Slice MTP section (after `if (!use_mtp)`) so we check the MTP arrays, not the NoDraft seqs[8]
        mtp_pos = bg_hip.find("all_room")
        if mtp_pos < 0:
            errs.append("R3_BGEN_LOST_ALL_ROOM_GUARD: sym_tp2_bgen_step_pair missing `all_room` length/context check")
        else:
            mtp_body = bg_hip[max(0, mtp_pos - 400) :]
            for arr_name, min_cap in (
                ("seqs", 8),
                ("anchors", 8),
                ("guesses", 8),
                ("v_seqs", 16),
                ("v_toks", 16),
                ("v_snap", 16),
                ("v_at", 16),
            ):
                ac = resolve_array_cap(bg_hip if arr_name == "kMaxMtpSlots" else mtp_body, arr_name)
                if ac is None:
                    # Try resolving constant defined earlier in bg_hip
                    am = re.search(rf"\b{re.escape(arr_name)}\s*\[\s*([^\]]+)\s*\]", mtp_body)
                    if am:
                        ac = resolve_int_const(bg_hip, am.group(1))
                if ac is None or ac < min_cap:
                    errs.append(f"R3_BGEN_MTP_STACK_TOO_SMALL[{arr_name}]: MTP {arr_name} capacity must be >= {min_cap} (got {ac})")

    bg_musa = extract_function_def(musa_dev, "sym_tp2_bgen_step_pair")
    if not bg_musa:
        errs.append("R3_BGEN_STEP_MISSING_MUSA: sym_tp2_bgen_step_pair missing under MUSA_DEVICE")
    else:
        m_um_m = re.search(r"active_b\.size\(\)\s*<=\s*(?:size_t\s*\(\s*)?(\w+)\s*\)?", bg_musa)
        um_vm = resolve_int_const(bg_musa, m_um_m.group(1)) if m_um_m else None
        if um_vm != 4:
            errs.append(f"R3_BGEN_MUSA_REGRESSION: MUSA sym_tp2_bgen_step_pair use_mtp max active_b must remain 4 (got {um_vm})")

    return errs


def audit_r4_qsa_and_gdn_r16(qsa_src: str, gdn_seams_src: str) -> List[str]:
    errs: List[str] = []
    for fname, src in (("qwen4_hip.cpp", qsa_src), ("seams_qwen4.cpp", gdn_seams_src)):
        for mode_name, defs in MODES.items():
            _, pp_errs = preprocess_conditional(src, defs)
            if pp_errs:
                errs.append(f"R4_PP_ERR[{fname}:{mode_name}]: {pp_errs}")

    qsa_hip, _ = preprocess_conditional(qsa_src, MODES["HIP_CXX_HOST"])
    gdn_hip, _ = preprocess_conditional(gdn_seams_src, MODES["HIP_CXX_HOST"])

    # 1. qwen4_hip.cpp: row_sparse >= 16, use_fp16_prep_rows decoupled from Q4IdxSeqs::kMax,
    #    and q4_idx_store_pool_seqs STILL strictly guarded by Q4IdxSeqs::kMax!
    q4_fn = extract_function_def(qsa_hip, "q4rows") or extract_function_def(qsa_hip, "q4attn")
    if not q4_fn:
        q4_fn = strip_comments(qsa_hip)
    m_rs = re.search(r"\bbool\s+row_sparse\s*\[\s*([^\]]+)\s*\]", q4_fn)
    if not m_rs:
        errs.append("R4_QSA_ROW_SPARSE_MISSING: row_sparse array missing in qwen4_hip.cpp")
    else:
        rs_expr = m_rs.group(1).strip()
        # Reject raw RowCaches::kMax (which is 8) without max(..., Fp16RowCaches::kMax) or >=16 constant
        if rs_expr == "RowCaches::kMax":
            errs.append("R4_QSA_ROW_SPARSE_STILL_8: row_sparse[RowCaches::kMax] silently drops sparse flags for rows 8..15")
        else:
            val = resolve_int_const(q4_fn, rs_expr)
            has_fp16_max = "Fp16RowCaches::kMax" in rs_expr or (
                bool(re.search(rf"\b{re.escape(rs_expr)}\s*=\s*[^;]*Fp16RowCaches::kMax", q4_fn))
            )
            if not has_fp16_max and (val is None or val < 16):
                errs.append(f"R4_QSA_ROW_SPARSE_TOO_SMALL: row_sparse[{rs_expr}] must be >= 16 or use Fp16RowCaches::kMax")
        # Bounds guard before `row_sparse[r_idx] = true` must NOT stay `<= RowCaches::kMax`
        if re.search(r"if\s*\(\s*i\s*\+\s*m_slot\s*<=\s*RowCaches::kMax\s*\)\s*\{\s*for\s*\([^)]*\)\s*row_sparse", q4_fn):
            errs.append("R4_QSA_ROW_SPARSE_GUARD_STILL_8: row_sparse write guard still capped at RowCaches::kMax (8)")

    # Check use_fp16_prep_rows does NOT depend on a variable capped at Q4IdxSeqs::kMax
    m_prep = re.search(r"\bconst\s+bool\s+use_fp16_prep_rows\s*=\s*([^;]+);", q4_fn)
    if not m_prep:
        errs.append("R4_QSA_USE_FP16_PREP_ROWS_MISSING: use_fp16_prep_rows missing in qwen4_hip.cpp")
    else:
        prep_expr = m_prep.group(1)
        # Find the boolean identifier in prep_expr that checks m_slot <= 2
        if re.search(r"\bpair_only\b", prep_expr):
            # If it uses `pair_only`, check whether `pair_only` is initialized with `Q4IdxSeqs::kMax`
            if re.search(r"\bbool\s+pair_only\s*=\s*n\s*<=\s*Q4IdxSeqs::kMax\s*;", q4_fn):
                errs.append("R4_QSA_FP16_PREP_BLOCKED_BY_Q4IDXSEQS: use_fp16_prep_rows still blocked by `pair_only = n <= Q4IdxSeqs::kMax` (8)")
        if "Fp16RowCaches::kMax" not in prep_expr:
            errs.append("R4_QSA_FP16_PREP_NO_FP16_KMAX: use_fp16_prep_rows must check n <= Fp16RowCaches::kMax")

    # CRITICAL STACK-OVERFLOW GUARD: every call to q4_idx_store_pool_seqs must still be guarded by Q4IdxSeqs::kMax!
    idx_calls = list(re.finditer(r"\bq4_idx_store_pool_seqs\s*\(", q4_fn))
    if not idx_calls:
        errs.append("R4_QSA_IDX_STORE_CALL_MISSING: q4_idx_store_pool_seqs call not found")
    else:
        # Collect variables defined as `... && n <= Q4IdxSeqs::kMax` or `n <= Q4IdxSeqs::kMax`
        idx_capped_vars = set(
            re.findall(r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*[^;]*n\s*<=\s*Q4IdxSeqs::kMax[^;]*;", q4_fn)
        )
        for cm in idx_calls:
            window_before = q4_fn[max(0, cm.start() - 450) : cm.start()]
            # Must be preceded by `if (... Q4IdxSeqs::kMax ...)` or `if (... <idx_capped_var> ...)`
            guarded = "Q4IdxSeqs::kMax" in window_before or any(
                re.search(rf"\bif\s*\([^)]*\b{re.escape(v)}\b", window_before) for v in idx_capped_vars
            )
            if not guarded:
                errs.append(
                    "R4_QSA_IDX_STORE_STACK_OVERFLOW: q4_idx_store_pool_seqs NOT guarded by `n <= Q4IdxSeqs::kMax` (8-slot stack OOB at n=16!)"
                )

    # 2. leapquant-v3/src/seams_qwen4.cpp: raw_fp16 && packed_proj n in [9..16] sequence-boundary chunking
    clean_gdn = strip_comments(gdn_hip)
    # Locate the `if (e->rows_of_)` block that contains `leap_q4_gdn_raw_fp16_step_seqs_fused`
    m_rows_of = re.search(r"\bif\s*\(\s*e->rows_of_\s*\)\s*\{", clean_gdn)
    if not m_rows_of:
        errs.append("R4_GDN_ROWS_OF_MISSING: `if (e->rows_of_)` block missing in seams_qwen4.cpp")
        return errs
    rows_of_blk = extract_balanced(clean_gdn, m_rows_of.end() - 1, "{", "}")
    if not rows_of_blk:
        errs.append("R4_GDN_ROWS_OF_UNBALANCED: could not extract `if (e->rows_of_)` block")
        return errs

    # Must handle n > SeqStates::kMax && n <= 16 (or similar chunk loop) calling leap_q4_gdn_raw_fp16_step_seqs_fused
    fused_calls = list(re.finditer(r"\bleap_q4_gdn_raw_fp16_step_seqs_fused\s*\(", rows_of_blk))
    if len(fused_calls) < 2:
        errs.append(
            "R4_GDN_R16_NO_CHUNKED_FUSED_PATH: seams_qwen4.cpp missing raw_fp16 && packed_proj n in [9..16] chunked `leap_q4_gdn_raw_fp16_step_seqs_fused` path"
        )
    else:
        # Inspect the second (n > SeqStates::kMax && n <= 16) fused block
        second_pos = fused_calls[1].start()
        r16_region = rows_of_blk[max(0, second_pos - 2600) : min(len(rows_of_blk), second_pos + 1600)]
        if not re.search(r"\bn\s*<=\s*16\b", r16_region):
            errs.append("R4_GDN_R16_NO_UPPER_BOUND_16: GDN R16 chunk path missing `n <= 16` guard")
        if "packed_proj" not in r16_region or "raw_fp16" not in r16_region:
            errs.append("R4_GDN_R16_MISSING_PACKED_RAW_GUARD: GDN R16 chunk path must require `raw_fp16 && packed_proj`")
        # Must chunk strictly on sequence boundaries (check chunk_rows + m <= SeqStates::kMax), NOT hardcoded 8+8
        has_seq_boundary = bool(
            re.search(r"\+\s*m\s*>\s*(?:strata::poly::)?SeqStates::kMax", r16_region)
            or re.search(r"\+\s*m\s*<=\s*(?:strata::poly::)?SeqStates::kMax", r16_region)
        )
        if not has_seq_boundary:
            errs.append(
                "R4_GDN_R16_NO_SEQ_BOUNDARY_CHECK: GDN R16 chunking must respect sequence boundaries (`chunk_rows + m <=/> SeqStates::kMax`) so a 2-row sequence is never split!"
            )
        # Must rebase local first offset by `- row0` (or equivalent chunk start variable)
        has_local_rebase = bool(
            re.search(r"\.first\s*\[[^\]]+\]\s*=\s*[^;]*-\s*[A-Za-z_]\w*", r16_region)
        )
        if not has_local_rebase:
            errs.append("R4_GDN_R16_NO_LOCAL_FIRST_REBASE: GDN R16 chunk path must rebase `first[k] = i - row0` to 0-based local rows")
        # Must offset all 6 tensor pointers by row0
        for ptr_name, stride_pat in (
            ("qkv_gate_", r"e->conv_dim_\s*\+\s*e->d_inner_"),
            ("beta_alpha_", r"2\s*\*\s*(?:std::size_t\s*\(\s*)?e->v_heads_|e->v_heads_\s*\*\s*2"),
            ("qkv_", r"e->conv_dim_"),
            ("alpha_", r"e->v_heads_"),
            ("beta_", r"e->v_heads_"),
            ("gated_", r"e->d_inner_"),
        ):
            if not re.search(rf"e->{re.escape(ptr_name)}\s*\+[^\n,)]*(?:{stride_pat})", r16_region):
                # Also allow precomputed offset var (`const size_t qg_off = ...`) added to `e->ptr + var`
                has_precomp = bool(
                    re.search(rf"e->{re.escape(ptr_name)}\s*\+\s*[A-Za-z_]\w*", r16_region)
                    and re.search(stride_pat, r16_region)
                )
                if not has_precomp:
                    errs.append(f"R4_GDN_R16_MISSING_PTR_OFFSET[{ptr_name}]: GDN R16 chunk path missing `e->{ptr_name}` row0 offset")
        if "musa_gdn_skip_wo_q8" not in r16_region:
            errs.append("R4_GDN_R16_NO_SKIP_WO_Q8: GDN R16 chunk path must query `musa_gdn_skip_wo_q8`")
        if not re.search(r"e->lin\s*\(\s*b\.wo\s*,\s*e->gated_\s*,\s*e->ao_\s*,\s*n\b", r16_region):
            errs.append("R4_GDN_R16_NO_SINGLE_WO_LIN: GDN R16 chunk path must run a single full-n `e->lin(b.wo, e->gated_, e->ao_, n, ...)`")

    return errs


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (0-FP baseline for 20-Mutant Kill Matrix)
# ---------------------------------------------------------------------------
def build_golden_fixtures() -> Dict[str, str]:
    u4_exp = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void u4_r16_pack_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) noexcept {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get16(uint64_t lo, uint64_t hi, int off) noexcept {
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFu);
}

template <bool HAS_SHARED, bool SPLIT_PROJ = true>
__global__ void imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids, int n) {
    uint64_t dst_lo = 0, dst_hi = 0;
    int eid = d_ids[0];
    if (eid < 0) return;
    u4_r16_pack_put(dst_lo, dst_hi, 0, 0u);
    uint32_t p = u4_r16_pack_get16(dst_lo, dst_hi, 0);
    (void)p;
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* slots_g = reinterpret_cast<HERD_GLOBAL_PTR(const void* const)>(d_slots_layer);
    const uint8_t* exp_base = static_cast<const uint8_t*>(slots_g[eid]);
#else
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
#endif
    (void)exp_base;
}

template <bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQ_H = false>
__global__ void imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids, int n) {
    uint64_t dst_lo = 0, dst_hi = 0;
    int eid = d_ids[0];
    if (eid < 0) return;
    u4_r16_pack_put(dst_lo, dst_hi, 0, 0u);
    uint32_t p = u4_r16_pack_get16(dst_lo, dst_hi, 0);
    (void)p;
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* slots_g = reinterpret_cast<HERD_GLOBAL_PTR(const void* const)>(d_slots_layer);
    const uint8_t* exp_base = static_cast<const uint8_t*>(slots_g[eid]);
#else
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
#endif
    (void)exp_base;
}

static inline void imma_launch_moe_dedup_r16(const void* const* d_slots_layer, int n) {
    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true><<<dim3(16, n), 256>>>(d_slots_layer, nullptr, n);
    imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, false, false><<<dim3(16, n), 256>>>(d_slots_layer, nullptr, n);
}

bool imma_u3_lmhead_argmax(int rows) {
    if (rows < 1 || rows > 16) return false;
    imma_u3_g256_dense_r8_argmax_kernel<<<dim3(1, unsigned((rows + 7) / 8)), 256>>>();
    return true;
}

bool imma_u3_lmhead_block_reduce_launch(int rows, size_t scratch_bytes) {
    if (rows < 1 || rows > 16) return false;
    size_t x_need = 0, b_m = 0, b_i = 0, b_s = 0;
    if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;
    if (rows >= 9) {
        imma_u3_g256_dense_r8_argmax_kernel<<<dim3(1, unsigned((rows + 7) / 8)), 256>>>();
    } else {
        imma_u3_g256_dense_rN_argmax_kernel<4, false><<<dim3(1, unsigned((rows + 3) / 4)), 256>>>();
    }
    return true;
}

bool imma_u4_moe_decode(int n, bool inline_has_parity) {
    if (inline_has_parity && (n != 1 || info.is_u3)) return false;
    const bool use_dedup = (n >= 2 && n <= 16) && !info.is_u3;
    if (use_dedup) {
        if (n > 8) {
            imma_launch_moe_dedup_r16(nullptr, n);
        }
        return true;
    }
    return true;
}
#endif
"""

    sym_hpp = r"""
inline bool sym_tp2_parse_env_value(const char* v) noexcept { return v && v[0] == '1'; }
inline bool sym_tp2_parse_rocm_env_value(const char* v) noexcept { return v && v[0] == '1'; }
inline bool sym_tp2_parse_rocm_ar_fp16_env_value(const char* v) noexcept { return v && v[0] == '1'; }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct SymMtpHPtrs {
    const float* p[8];
};
#endif
"""

    sym_hip = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
constexpr int kSymTp2LmMaxRows = 32;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void sym_tp2_allreduce_1cta_fp16_kernel() {}
__global__ void sym_tp2_ar_push_fp16_kernel() {}
__global__ void sym_tp2_ar_add_fp16_kernel() {}
__global__ void sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel() {}
__global__ void sym_tp2_moe_combine_push_fp16_kernel() {}
__global__ void sym_tp2_ar_gr_write_fp16_kernel() {}
#endif
__global__ void sym_tp2_lmhead_reduce_bar2_merge_kernel(int rows) {
    for (int r = 0; r < rows; ++r) { (void)r; }
}
bool sym_tp2_lmhead_argmax_segmented(int rows) noexcept {
    if (rows < 1 || rows > 16) return false;
    return true;
}
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_tp2_mtp_eh_concat_ptrs(SymMtpHPtrs h_ptrs, int m) noexcept {
    if (m < 1 || m > 8) return false;
    for (int k = 0; k < m; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    return true;
}
#endif
#endif
"""

    seams = r"""
bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev) {
    if (n > 8 && n <= 16) {
        const size_t xq_off = (size_t(8) * size_t(e->n_embd_) / 32u) * 36u;
        void* xq2 = out_xq ? static_cast<void*>(static_cast<uint8_t*>(out_xq) + xq_off) : nullptr;
        return q4_gr_try_seg_fused(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, 8, write_prev) &&
               q4_gr_try_seg_fused(
                   e, w,
                   r_io + size_t(8) * size_t(e->hc_) * size_t(e->n_embd_),
                   block_out ? (block_out + size_t(8) * size_t(e->n_embd_)) : nullptr,
                   prev_inj ? (prev_inj + size_t(8) * size_t(e->hc_)) : nullptr,
                   out_mixed + size_t(8) * size_t(e->n_embd_),
                   xq2,
                   out_inj ? (out_inj + size_t(8) * size_t(e->hc_)) : nullptr,
                   n - 8, write_prev);
    }
    return true;
}

bool sym_tp2_run_rows_pair(int n) {
    if (n < 1 || n > 16) return false;
    return true;
}

bool sym_tp2_draft_batch_pair(int m, int step_i) {
#if defined(STRATA_USE_HIP)
    constexpr int kMaxDraftM = 8;
#else
    constexpr int kMaxDraftM = 4;
#endif
    if (m < 1 || m > kMaxDraftM || step_i < 0) return false;
    if (step_i > 0 && m != 1) return false;
    int64_t pos_arr[kMaxDraftM] = {};
    int64_t turn_arr[kMaxDraftM] = {};
    int rows0[kMaxDraftM]{}, rows1[kMaxDraftM]{};
    long long h_at[2 * kMaxDraftM]{};
    (void)pos_arr; (void)turn_arr; (void)rows0; (void)rows1; (void)h_at;
    return true;
}

bool sym_tp2_bgen_step_pair() {
#if defined(STRATA_USE_HIP)
    constexpr int kMaxMtpSlots = 8;
#else
    constexpr int kMaxMtpSlots = 4;
#endif
    const bool use_mtp = (active_b.size() >= 1 && active_b.size() <= size_t(kMaxMtpSlots));
    if (!use_mtp) return true;
    int seqs[kMaxMtpSlots]{};
    int32_t anchors[kMaxMtpSlots]{};
    bool all_room = true;
    int32_t guesses[kMaxMtpSlots]{};
    int v_seqs[2 * kMaxMtpSlots]{};
    int32_t v_toks[2 * kMaxMtpSlots]{};
    int v_snap[2 * kMaxMtpSlots]{};
    int64_t v_at[2 * kMaxMtpSlots]{};
    (void)seqs; (void)anchors; (void)all_room; (void)guesses;
    (void)v_seqs; (void)v_toks; (void)v_snap; (void)v_at;
    return true;
}
"""

    qsa_hip = r"""
void q4rows(Qwen4* e, int n) {
    constexpr int kMaxRowSparse = (RowCaches::kMax > herd::qsa_fp16::Fp16RowCaches::kMax)
                                      ? RowCaches::kMax
                                      : herd::qsa_fp16::Fp16RowCaches::kMax;
    bool row_sparse[kMaxRowSparse]{};
    bool pair_only_m2 = true;
    for (int i = 0; i < n;) {
        int m_slot = 2;
        if (m_slot > 2) pair_only_m2 = false;
        if (i + m_slot <= kMaxRowSparse) {
            for (int r_idx = i; r_idx < i + m_slot; ++r_idx) row_sparse[r_idx] = true;
        }
        i += m_slot;
    }
    const bool pair_only_idx = pair_only_m2 && n <= Q4IdxSeqs::kMax;
    const bool use_fp16_prep_rows = pair_only_m2 && at && n >= 1 && n <= herd::qsa_fp16::Fp16RowCaches::kMax;
    if (use_fp16_prep_rows) {
        q4_prep_fp16_rows_host_musa();
    } else {
        if (pair_only_idx && at) {
            q4_idx_store_pool_seqs();
        }
    }
    if (pair_only_idx) {
        q4_idx_store_pool_seqs();
    }
}
"""

    gdn_seams = r"""
void gdn_step(Qwen4* e, int n, bool raw_fp16, bool packed_proj) {
    if (e->rows_of_) {
        if (n <= strata::poly::SeqStates::kMax) {
            if (raw_fp16 && packed_proj) {
                herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused();
                return;
            }
        }
        if (raw_fp16 && packed_proj && n > strata::poly::SeqStates::kMax && n <= 16) {
            void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
            for (int row0 = 0; row0 < n;) {
                strata::poly::SeqStates conv_c{};
                herd::leapquant::SeqBatch batch_c{};
                int chunk_rows = 0;
                int i = row0;
                while (i < n && conv_c.n < strata::poly::SeqStates::kMax) {
                    const int seq = e->rows_of_[i].seq;
                    const int m = (i + 1 < n && e->rows_of_[i + 1].seq == seq) ? 2 : 1;
                    if (chunk_rows > 0 && chunk_rows + m > strata::poly::SeqStates::kMax) break;
                    conv_c.first[conv_c.n] = batch_c.first[conv_c.n] = i - row0;
                    conv_c.rows[conv_c.n] = batch_c.rows[conv_c.n] = m;
                    ++conv_c.n;
                    chunk_rows += m;
                    i += m;
                }
                batch_c.n = conv_c.n;
                void* q8_c = raw_wo_q8
                    ? static_cast<void*>(static_cast<char*>(raw_wo_q8) + (std::size_t(row0) * e->d_inner_ / 32) * 36)
                    : nullptr;
                herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused(
                    e->qkv_gate_ + std::size_t(row0) * (e->conv_dim_ + e->d_inner_),
                    e->beta_alpha_ + std::size_t(row0) * (2 * e->v_heads_),
                    e->qkv_ + std::size_t(row0) * e->conv_dim_,
                    e->alpha_ + std::size_t(row0) * e->v_heads_,
                    e->beta_ + std::size_t(row0) * e->v_heads_,
                    e->gated_ + std::size_t(row0) * e->d_inner_,
                    chunk_rows, q8_c);
                row0 = i;
            }
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
            return;
        }
    }
}
"""
    return {
        "u4_exp": u4_exp,
        "sym_hpp": sym_hpp,
        "sym_hip": sym_hip,
        "seams": seams,
        "qsa_hip": qsa_hip,
        "gdn_seams": gdn_seams,
    }


def run_all_audits(fx: Dict[str, str]) -> List[str]:
    return (
        audit_r1_moe_r16(fx["u4_exp"])
        + audit_r2_lmhead_and_sym_tp2(fx["u4_exp"], fx["sym_hpp"], fx["sym_hip"])
        + audit_r3_seams_gr_and_b8_mtp(fx["seams"])
        + audit_r4_qsa_and_gdn_r16(fx["qsa_hip"], fx["gdn_seams"])
    )


# 20 targeted single-fault adversarial mutants (name, target_file_key, mutator, expected_rule_prefix)
MUTANTS: Tuple[Tuple[str, str, Callable[[str], str], str], ...] = (
    (
        "M01_R1_GU_DROP_EID_NEG_GUARD",
        "u4_exp",
        lambda s: s.replace("if (eid < 0) return;", "/* dropped */", 1),
        "R1_GU_R16_NO_EID_NEG_GUARD",
    ),
    (
        "M02_R1_DOWN_EID_NEG_AFTER_SLOTS_DEREF",
        "u4_exp",
        lambda s: re.sub(
            r"(imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel[\s\S]*?)if \(eid < 0\) return;([\s\S]*?const uint8_t\* exp_base = static_cast<const uint8_t\*>\(slots_g\[eid\]\);)",
            r"\1\2\n    if (eid < 0) return;",
            s,
            count=1,
        ),
        "R1_DOWN_R16_EID_NEG_AFTER_DEREF",
    ),
    (
        "M03_R1_R16_DROP_HERD_GLOBAL_PTR",
        "u4_exp",
        lambda s: s.replace("HERD_GLOBAL_PTR(const void* const)", "const void* const*", 1),
        "R1_GU_R16_NO_GLOBAL_PTR_HIP",
    ),
    (
        "M04_R1_PACK_PUT_SHIFT_UB",
        "u4_exp",
        lambda s: s.replace("((pos - 8) * 8)", "(pos * 8)"),
        "R1_PACK_PUT_SHIFT_UB",
    ),
    (
        "M05_R1_MOE_DECODE_CAP_STILL_8",
        "u4_exp",
        lambda s: s.replace("n >= 2 && n <= 16", "n >= 2 && n <= 8"),
        "R1_MOE_DECODE_DEDUP_NOT_16",
    ),
    (
        "M06_R1_MOE_DECODE_DROP_PARITY_POKA_YOKE",
        "u4_exp",
        lambda s: s.replace("if (inline_has_parity && (n != 1 || info.is_u3)) return false;", ""),
        "R1_MOE_DECODE_LOST_PARITY_POKA_YOKE",
    ),
    (
        "M07_R1_IMPORT_X17B_SLC_DIRECT_REGRESSION",
        "u4_exp",
        lambda s: s.replace("bool imma_u4_moe_decode(", "__global__ void imma_u4_c64_perhead128_256cta_slc_rN_kernel() {}\nbool imma_u4_moe_decode("),
        "R1_X17B_SLC_DIRECT_FORBIDDEN",
    ),
    (
        "M08_R2_LMHEAD_BLOCK_LAUNCH_STILL_8",
        "u4_exp",
        lambda s: s.replace(
            "bool imma_u3_lmhead_block_reduce_launch(int rows, size_t scratch_bytes) {\n    if (rows < 1 || rows > 16) return false;",
            "bool imma_u3_lmhead_block_reduce_launch(int rows, size_t scratch_bytes) {\n    if (rows < 1 || rows > 8) return false;",
        ),
        "R2_LMHEAD_BLOCK_LAUNCH_CAP_NOT_16",
    ),
    (
        "M09_R2_LMHEAD_DROP_SCRATCH_CHECK",
        "u4_exp",
        lambda s: s.replace("if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;", ""),
        "R2_LMHEAD_BLOCK_LAUNCH_NO_SCRATCH_CHECK",
    ),
    (
        "M10_R2_SYMMTP_HPTRS_STILL_P4",
        "sym_hpp",
        lambda s: s.replace("const float* p[8];", "const float* p[4];"),
        "R2_SYMMTP_HPTRS_CAP_LT_8",
    ),
    (
        "M11_R2_LMHEAD_SEGMENTED_STILL_8",
        "sym_hip",
        lambda s: s.replace("if (rows < 1 || rows > 16) return false;", "if (rows < 1 || rows > 8) return false;"),
        "R2_LMHEAD_SEGMENTED_CAP_NOT_16",
    ),
    (
        "M12_R2_MTP_EH_CONCAT_STILL_4",
        "sym_hip",
        lambda s: s.replace("if (m < 1 || m > 8) return false;", "if (m < 1 || m > 4) return false;"),
        "R2_MTP_EH_CONCAT_CAP_NOT_8",
    ),
    (
        "M13_R3_GR_R16_DROP_RIO_OFFSET",
        "seams",
        lambda s: s.replace("r_io + size_t(8) * size_t(e->hc_) * size_t(e->n_embd_),", "r_io,"),
        "R3_GR_R16_BAD_RIO_OFFSET",
    ),
    (
        "M14_R3_DRAFT_BATCH_HAT_STACK_OVERFLOW",
        "seams",
        lambda s: s.replace("long long h_at[2 * kMaxDraftM]{};", "long long h_at[8]{};"),
        "R3_DRAFT_BATCH_STACK_TOO_SMALL[h_at]",
    ),
    (
        "M15_R3_BGEN_VSEQS_STACK_OVERFLOW",
        "seams",
        lambda s: s.replace("int v_seqs[2 * kMaxMtpSlots]{};", "int v_seqs[8]{};"),
        "R3_BGEN_MTP_STACK_TOO_SMALL[v_seqs]",
    ),
    (
        "M16_R3_BGEN_BREAK_MUSA_CAP_4",
        "seams",
        lambda s: s.replace("#else\n    constexpr int kMaxMtpSlots = 4;", "#else\n    constexpr int kMaxMtpSlots = 8;"),
        "R3_BGEN_MUSA_REGRESSION",
    ),
    (
        "M17_R4_QSA_ROW_SPARSE_STILL_8",
        "qsa_hip",
        lambda s: s.replace("bool row_sparse[kMaxRowSparse]{};", "bool row_sparse[RowCaches::kMax]{};"),
        "R4_QSA_ROW_SPARSE_STILL_8",
    ),
    (
        "M18_R4_QSA_IDX_STORE_OVERFLOW_Q4IDXSEQS",
        "qsa_hip",
        lambda s: s.replace("const bool pair_only_idx = pair_only_m2 && n <= Q4IdxSeqs::kMax;", "const bool pair_only_idx = pair_only_m2;"),
        "R4_QSA_IDX_STORE_STACK_OVERFLOW",
    ),
    (
        "M19_R4_GDN_R16_FORGOT_LOCAL_FIRST_REBASE",
        "gdn_seams",
        lambda s: s.replace("batch_c.first[conv_c.n] = i - row0;", "batch_c.first[conv_c.n] = i;"),
        "R4_GDN_R16_NO_LOCAL_FIRST_REBASE",
    ),
    (
        "M20_R4_GDN_R16_FIXED_SPLIT_8_8_SPLITS_SEQ",
        "gdn_seams",
        lambda s: s.replace("if (chunk_rows > 0 && chunk_rows + m > strata::poly::SeqStates::kMax) break;", "if (chunk_rows >= 8) break;"),
        "R4_GDN_R16_NO_SEQ_BOUNDARY_CHECK",
    ),
)


# ---------------------------------------------------------------------------
# Unit Test Suite (Constrained Combinatorial Testing + Table-Driven Oracles)
# ---------------------------------------------------------------------------
class RocmWaveR5bB8MtpR16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_fx = {
            "u4_exp": SRC_U4_EXP.read_text(encoding="utf-8"),
            "sym_hpp": HDR_SYM_TP2.read_text(encoding="utf-8"),
            "sym_hip": SRC_SYM_TP2.read_text(encoding="utf-8"),
            "seams": SRC_GM_SEAMS.read_text(encoding="utf-8"),
            "qsa_hip": SRC_QSA_HIP.read_text(encoding="utf-8"),
            "gdn_seams": SRC_GDN_SEAMS.read_text(encoding="utf-8"),
        }

    def test_subset_r1_moe_r16_dedup_tp2_skip_neg_and_live_ubsan_pack_oracle(self) -> None:
        """Subset {R1}: R16 dedup MoE static audit + 128-bit pack Python & live g++ UBSan oracle."""
        errs = audit_r1_moe_r16(self.live_fx["u4_exp"])
        self.assertEqual(errs, [], "\n".join(errs))

        # Pure Python bit-level oracle across all 16 slots x 7 adversarial byte values (incl. 7->8 split)
        adv_vals = (0, 1, 7, 15, 63, 127, 255)
        for v_idx, base_v in enumerate(adv_vals):
            lo, hi = 0, 0
            expected = [(base_v + pos * 13 + v_idx) & 0xFF for pos in range(16)]
            for pos, val in enumerate(expected):
                lo, hi = oracle_u4_r16_pack_put(lo, hi, pos, val)
            for off in range(0, 16, 2):
                got16 = oracle_u4_r16_pack_get16(lo, hi, off)
                want16 = expected[off] | (expected[off + 1] << 8)
                self.assertEqual(got16, want16, f"pack mismatch at off={off}, base_v={base_v}")

        # Live g++ -fsanitize=undefined execution against extracted live u4_r16_pack_put / get16
        gxx = shutil.which("g++")
        if gxx:
            hip_dev, _ = preprocess_conditional(self.live_fx["u4_exp"], MODES["HIP_DEVICE"])
            put_src = extract_function_def(hip_dev, "u4_r16_pack_put")
            get_src = extract_function_def(hip_dev, "u4_r16_pack_get16")
            self.assertIsNotNone(put_src)
            self.assertIsNotNone(get_src)
            harness = f"""
#include <cstdint>
#include <cstdio>
#define __device__
#define __forceinline__ inline
{put_src}
{get_src}
int main() {{
    const uint32_t vals[7] = {{0u, 1u, 7u, 15u, 63u, 127u, 255u}};
    for (int vi = 0; vi < 7; ++vi) {{
        uint64_t lo = 0, hi = 0;
        uint32_t exp_b[16];
        for (int p = 0; p < 16; ++p) {{
            exp_b[p] = (vals[vi] + uint32_t(p * 17 + vi * 5)) & 0xFFu;
            u4_r16_pack_put(lo, hi, p, exp_b[p] | 0xA500u); // dirty upper bits must be masked!
        }}
        for (int off = 0; off < 16; off += 2) {{
            uint32_t got = u4_r16_pack_get16(lo, hi, off);
            uint32_t want = exp_b[off] | (exp_b[off + 1] << 8);
            if (got != want) {{
                std::fprintf(stderr, "FAIL vi=%d off=%d got=0x%x want=0x%x\\n", vi, off, got, want);
                return 2;
            }}
        }}
    }}
    return 0;
}}
"""
            with tempfile.TemporaryDirectory() as td:
                cpp = Path(td) / "pack_ubsan.cpp"
                exe = Path(td) / "pack_ubsan"
                cpp.write_text(harness, encoding="utf-8")
                comp = subprocess.run(
                    [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=all", str(cpp), "-o", str(exe)],
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(comp.returncode, 0, f"g++ UBSan compile failed:\n{comp.stderr}")
                run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=15)
                self.assertEqual(run.returncode, 0, f"UBSan runtime failed:\n{run.stderr}")

    def test_subset_r2_lmhead_and_sym_tp2_r16_ext_and_scratch_oracle(self) -> None:
        """Subset {R2} + {R1, R2}: lm_head R16, SymMtpHPtrs::p[8], scratch byte budget oracle."""
        errs = audit_r2_lmhead_and_sym_tp2(
            self.live_fx["u4_exp"], self.live_fx["sym_hpp"], self.live_fx["sym_hip"]
        )
        self.assertEqual(errs, [], "\n".join(errs))

        # Table-driven Algorithm G scratch budget oracle (work_bytes = 896 KiB for 1 MiB decode scratch)
        work_bytes = (1 << 20) - (128 << 10)
        cases = (
            # (rows, local_eff, should_fit)
            (1, 124160, True),
            (4, 124160, True),
            (8, 124160, True),
            (9, 124160, True),
            (12, 124160, True),
            (16, 124160, True),
            (16, 65536, True),
            (16, 24576, True),
            (40, 124160, False),  # extreme witness that must exceed 896 KiB
        )
        for rows, local_eff, should_fit in cases:
            need, blocks = oracle_lmhead_scratch_bytes(rows, local_eff)
            self.assertEqual(need <= work_bytes, should_fit, f"rows={rows} local_eff={local_eff} need={need} blocks={blocks}")

    def test_subset_r3_seams_gr_r16_and_b8_mtp_orchestration(self) -> None:
        """Subset {R3} + {R2, R3}: GR 2-chunk 8+(n-8) + Sym-TP2 B=8 MTP orchestration & stack caps."""
        errs = audit_r3_seams_gr_and_b8_mtp(self.live_fx["seams"])
        self.assertEqual(errs, [], "\n".join(errs))

    def test_subset_r4_qsa_fp16_and_gdn_r16_fastpath_and_seq_boundary_oracle(self) -> None:
        """Subset {R4} + {R3, R4}: QSA FP16 n=16 fast path + GDN sequence-boundary chunking oracle."""
        errs = audit_r4_qsa_and_gdn_r16(self.live_fx["qsa_hip"], self.live_fx["gdn_seams"])
        self.assertEqual(errs, [], "\n".join(errs))

        # Algorithm G table-driven sequence-boundary chunker witnesses (including odd-row split traps!)
        seq_shapes = (
            # (seq_row_counts, expected_chunk_row_counts)
            ([2] * 8, [8, 8]),                    # canonical B=8 --batch-mtp (16 rows -> 4+4 seqs)
            ([2, 2, 2, 1, 2], [7, 2]),            # CRITICAL WITNESS: naive 8+1 splits seq 4 in half!
            ([1] * 9, [8, 1]),                    # 9 single-row seqs
            ([2, 1, 2, 1, 2, 1, 2], [8, 3]),      # alternating 2/1 -> 8 + 3
            ([1, 2, 2, 2, 2, 2, 2, 2], [7, 8]),   # 1+2+2+2=7 (next 2 would be 9>8!) then 2+2+2+2=8
            ([2, 2, 2, 2, 1, 2, 2, 2], [8, 7]),   # 8 + 7
        )
        for shape, exp_chunks in seq_shapes:
            chunks = oracle_gdn_seq_boundary_chunker(shape, k_max_rows=8, k_max_seqs=8)
            got_rows = [c[1] for c in chunks]
            self.assertEqual(got_rows, exp_chunks, f"shape={shape} chunks={chunks}")
            # Verify full partition, local 0-rebase, and zero split sequences
            cursor = 0
            seq_idx = 0
            for row0, crows, entries in chunks:
                self.assertEqual(row0, cursor)
                self.assertTrue(1 <= crows <= 8)
                self.assertEqual(entries[0][0], 0)
                loc = 0
                for first_loc, m in entries:
                    self.assertEqual(first_loc, loc)
                    self.assertEqual(m, shape[seq_idx], "sequence was illegally split across chunks!")
                    loc += m
                    seq_idx += 1
                self.assertEqual(loc, crows)
                cursor += crows
            self.assertEqual(cursor, sum(shape))
            self.assertEqual(seq_idx, len(shape))

    def test_subset_r5_adversarial_20_mutant_kill_matrix(self) -> None:
        """Subset {R5}: 0-FP canonical golden fixture + 20/20 single-fault adversarial mutants killed."""
        golden = build_golden_fixtures()
        golden_errs = run_all_audits(golden)
        self.assertEqual(golden_errs, [], f"Golden fixture false positives:\n" + "\n".join(golden_errs))

        self.assertGreaterEqual(len(MUTANTS), 20)
        survived: List[str] = []
        wrong_rule: List[str] = []
        for mname, key, mutator, expected_prefix in MUTANTS:
            mutated = dict(golden)
            before = golden[key]
            after = mutator(before)
            self.assertNotEqual(after, before, f"Mutant {mname} was a no-op!")
            mutated[key] = after
            m_errs = run_all_audits(mutated)
            if not m_errs:
                survived.append(mname)
            elif not any(e.startswith(expected_prefix) for e in m_errs):
                wrong_rule.append(f"{mname}: expected '{expected_prefix}', got {m_errs}")

        self.assertEqual(survived, [], f"Mutants survived: {survived}")
        self.assertEqual(wrong_rule, [], f"Mutants killed by wrong rule: {wrong_rule}")


if __name__ == "__main__":
    unittest.main()
