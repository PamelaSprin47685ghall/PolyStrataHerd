#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Live gfx1030 Assembly Oracle +
IEEE-754 Mathematical Oracle + 18-Mutant Kill Matrix for Wave R3-C:
  RDNA2 gfx1030 Kernel Specializations + Zero-Barrier Wave32 Fused Parity Router +
  GDN O-07 Fusion Unlock + Sym-TP2 3-Step w=4 Full-Graph MTP.

Ordered Requirements (N = 5, strict dependency order):
  R1_DS_SWIZZLE_AND_GLOBAL_PTR
      herd_rocm_compat.cuh under HIP device/host vs MUSA/CUDA:
      - shfl_xor_sync dispatches 32-bit constant lane_mask in {1,2,4,8,16} at
        width==32 to __builtin_amdgcn_ds_swizzle(..., (lane_mask << 10) | 0x1f),
        falling back to __shfl_xor for dynamic masks or width != 32.
      - HERD_GLOBAL_PTR(T) expands to `T __attribute__((address_space(1)))*`
        under HIP device compile and plain `T*` on host / non-HIP.
      - Live `/opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 -S` assembly
        proof: `ds_swizzle_b32` emitted (0 `ds_bpermute_b32`) for f32/u32/i32
        constant masks, and `global_load_dwordx4` emitted (0 `flat_load_dwordx4`)
        for indirect table loads via HERD_GLOBAL_PTR; host+device `-Werror` clean.
  R2_ROUTE_TOP8_WAVE32_AND_PARITY_ORACLE
      grouped.{hpp,hip}:
      - musa_route_top8(..., int parity_rank = -1) backwards-compatible signature.
      - HIP branch launches 1-Wave32 (32 threads, 0 __syncthreads(), __shfl_xor_sync).
      - MUSA branch preserves 128-thread SMEM tree and launch geometry.
      - Exact global-first ordering invariant: top-8 selection AND softmax
        normalization with denom=fmaxf(sum, 6.103515625e-5f) run across ALL
        experts BEFORE parity_rank masks non-local slots to (id=-1, w=0.0f).
      - Python IEEE-754 oracle over (n_expert x parity_rank x adversarial dists):
        0-ULP Wave32 vs 128T equivalence, -0.0f/+0.0f canonical tie-break
        (smaller ID wins), strict sum(w_even) + sum(w_odd) == sum(w_global).
  R3_RDNA2_KERNELS_ZERO_BARRIER_AND_MUSA_PRESERVATION
      - imma_repack.hip: exec_c64_fw256_tile_2048 both kt loops guarded with
        `#pragma unroll 1` under HIP device compile (0 L0 I-cache thrash).
      - imma_u4_experts.hip:
          * HERD_GLOBAL_PTR on indirect expert pointers in gu_sk2_256,
            down_fw256_r128_inline_q512, and down_zerosync_combine;
          * u4_down_warp_dot under HIP uses exact masks {1, 2, 8, 16}
            (NEVER mask 4 which corrupts the two warp-owned columns!) with
            0 __syncthreads() and 0 s_dot access; MUSA preserves SMEM 0-shfl;
          * u3_quant_h512_256t (<=4 barriers, no 32-iter serial SMEM loop)
            and u4_block_{max,sum}_{128_smem,256_smem128} use Wave32 shuffle
            under HIP; MUSA preserves 0-shfl SMEM;
          * gu_sk2_256 INLINE_TOP8 uses Wave32 shuffle under HIP (no 128T SMEM
            tree); MUSA preserves 128T SMEM tree.
      - imma_gr_u4_asym.hip:
          * gr_asym_block_max_256_smem (Wave32 shuffle, <=2 barriers) and
            gr_asym_reduce4_{f,f_pair,u,u_pair}_smem (0 __syncthreads(),
            masks 1 & 2) under HIP; MUSA preserves SMEM.
  R4_SEAMS_GDN_O07_FUSED_ROUTE_AND_3STEP_W4_MTP
      features/grouped-moe/src/seams.cpp (4-mode preprocessor expansion):
      - All 5 GDN O-07 exports (herd_imma_has_u4_dense + 4x
        herd_imma_gdn_mixed2_conv_gates_{r1,r2,rN,seqs4}) defined with default
        visibility in HIP_CXX_HOST, guarded at entry by imma_repack_active(),
        with 0 leakage of tp2_lookup_dense / g_packed_dparity / MUSA-only hooks.
      - moe_card and q4_route_card pass parity_rank inline to musa_route_top8
        and omit redundant sym_tp2_filter_parity_ids on the fused hit path,
        while retaining sym_tp2_filter_parity_ids on fallback routes.
      - sym_tp2_draft_batch_pair(..., int step_i = 0, bool save_own = false):
        rejects step_i < 0 or (step_i > 0 && m != 1); computes pos = pos_ + step_i;
        reads hn_ + draft_h_floats() when step_i > 0; copies r_ -> hn_ + dh after
        layer_tail & before gr_read(d_hc_head_) when save_own; encodes step_i &
        save_own in Graph key make_dkey; NEVER overwrites ahead_pos_/ahead_tok_
        when step_i > 0.
      - rocm_sym_tp2_draft accepts i >= 0 with max_context bound check and
        passes save_own = (e->opt_.window > i + 2) to sym_tp2_draft_batch_pair.
  R5_ADVERSARIAL_MUTANT_KILL_MATRIX
      18 targeted single-fault adversarial mutants against a canonical golden
      fixture: 0 false positives on golden, 18/18 killed by exact rule ID.

Algorithm G Coordinate Axes:
  - Build mode axis : {HIP_DEVICE, HIP_CXX_HOST, HIP_MINIMAL, MUSA_DEVICE, MUSA_CXX_HOST, CUDA_CXX_HOST}
  - Shuffle axis    : {float, uint32_t, int32_t} x {const mask 1/2/4/8/16, dyn mask} x {width 32, width 16}
  - Routing axis    : n_expert {8, 128, 256} x parity_rank {-1, 0, 1} x 7 adversarial distributions
  - MTP step axis   : window {2, 3, 4} x step_i {0, 1, 2} x m {1, 2, 4} x save_own {F, T}
  - Fallback axis   : {fused musa_route_top8 hit, fallback route_card/original_q4_route_card}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r3c_rdna2_mtp_test.py -v
"""

from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"

HDR_COMPAT = GM_SRC / "herd_rocm_compat.cuh"
HDR_GROUPED = GM_SRC / "grouped.hpp"
SRC_GROUPED = GM_SRC / "grouped.hip"
SRC_REPACK = GM_SRC / "imma_repack.hip"
SRC_U4_EXPERTS = GM_SRC / "imma_u4_experts.hip"
SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

HIPCC = Path("/opt/rocm/bin/hipcc")

ORDERED_REQS: Tuple[str, ...] = (
    "R1_DS_SWIZZLE_AND_GLOBAL_PTR",
    "R2_ROUTE_TOP8_WAVE32_AND_PARITY_ORACLE",
    "R3_RDNA2_KERNELS_ZERO_BARRIER_AND_MUSA_PRESERVATION",
    "R4_SEAMS_GDN_O07_FUSED_ROUTE_AND_3STEP_W4_MTP",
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
    "HIP_MINIMAL": {
        "STRATA_USE_HIP": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

GDN_O07_EXPORTS: Tuple[str, ...] = (
    "herd_imma_has_u4_dense",
    "herd_imma_gdn_mixed2_conv_gates_r1",
    "herd_imma_gdn_mixed2_conv_gates_r2",
    "herd_imma_gdn_mixed2_conv_gates_rN",
    "herd_imma_gdn_mixed2_conv_gates_seqs4",
)


# ---------------------------------------------------------------------------
# Comment/String Stripper, C Preprocessor Branch Evaluator & Function Extractor
# ---------------------------------------------------------------------------

def strip_comments_preserve_len(text: str) -> str:
    """Replace C/C++ comments with spaces (preserving newlines and 1:1 length)."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = text[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif ch == q:
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(r"//.*$", "", expr).strip()
    s = re.sub(r"/\*.*?\*/", " ", s).strip()
    if not s:
        return False

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_branches(text: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Expand #if/#ifdef/#ifndef/#elif/#else/#endif and track local #define/#undef."""
    macros = dict(base_macros)
    # Pre-seed standard project derived macros when not overridden.
    if macros.get("__MUSA_BUILD__") or macros.get("STRATA_USE_HIP") or macros.get("__HIP_PLATFORM_AMD__"):
        macros.setdefault("HERD_IMMA_BACKEND", 1)
    clean = strip_comments_preserve_len(text)
    raw_lines = text.splitlines(keepends=True)
    clean_lines = clean.splitlines(keepends=True)

    # Stack entries: (parent_active, branch_taken, current_active, line_no)
    stack: List[List[object]] = []
    out: List[str] = []
    errors: List[str] = []

    i = 0
    n = len(raw_lines)
    while i < n:
        ln = clean_lines[i]
        raw_ln = raw_lines[i]
        # Handle backslash line continuation on preprocessor directives.
        stripped = ln.lstrip()
        if stripped.startswith("#"):
            joined = stripped.rstrip("\r\n")
            end_i = i
            while joined.endswith("\\") and end_i + 1 < n:
                end_i += 1
                joined = joined[:-1] + " " + clean_lines[end_i].strip()
            m_dir = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)", joined)
            if m_dir:
                kw = m_dir.group(1)
                arg = m_dir.group(2).strip()
                parent_act = bool(stack[-1][2]) if stack else True
                if kw == "ifdef":
                    cond = bool(macros.get(arg.split()[0], 0)) if arg else False
                    act = parent_act and cond
                    stack.append([parent_act, cond, act, i + 1])
                elif kw == "ifndef":
                    cond = not bool(macros.get(arg.split()[0], 0)) if arg else True
                    act = parent_act and cond
                    stack.append([parent_act, cond, act, i + 1])
                elif kw == "if":
                    cond = _eval_pp_expr(arg, macros)
                    act = parent_act and cond
                    stack.append([parent_act, cond, act, i + 1])
                elif kw == "elif":
                    if not stack:
                        errors.append(f"PP_UNMATCHED_ELIF at line {i + 1}")
                    else:
                        top = stack[-1]
                        if bool(top[0]) and not bool(top[1]):
                            cond = _eval_pp_expr(arg, macros)
                            top[1] = cond
                            top[2] = cond
                        else:
                            top[2] = False
                elif kw == "else":
                    if not stack:
                        errors.append(f"PP_UNMATCHED_ELSE at line {i + 1}")
                    else:
                        top = stack[-1]
                        top[2] = bool(top[0]) and not bool(top[1])
                        top[1] = True
                elif kw == "endif":
                    if not stack:
                        errors.append(f"PP_UNMATCHED_ENDIF at line {i + 1}")
                    else:
                        stack.pop()
                elif kw == "define" and parent_act:
                    dm = re.match(r"([A-Za-z_]\w*)(?:\([^)]*\))?(?:\s+(.*))?$", arg)
                    if dm:
                        dname = dm.group(1)
                        dval = (dm.group(2) or "1").strip()
                        if re.fullmatch(r"\d+[uUlL]*", dval):
                            macros[dname] = int(re.sub(r"[uUlL]+$", "", dval))
                        else:
                            macros[dname] = 1
                    # Keep active #define lines in output so macro definitions can be audited.
                    for k in range(i, end_i + 1):
                        out.append(raw_lines[k])
                    i = end_i + 1
                    continue
                elif kw == "undef" and parent_act:
                    uname = arg.split()[0] if arg else ""
                    if uname:
                        macros.pop(uname, None)
                # Preserve non-branch directives like #pragma in active branches.
                i = end_i + 1
                continue
            else:
                parent_act = bool(stack[-1][2]) if stack else True
                if parent_act:
                    for k in range(i, end_i + 1):
                        out.append(raw_lines[k])
                i = end_i + 1
                continue

        if not stack or bool(stack[-1][2]):
            out.append(raw_ln)
        i += 1

    for entry in stack:
        errors.append(f"PP_UNCLOSED_IF starting at line {entry[3]}")
    return "".join(out), errors


def extract_function_def(src: str, func_name: str) -> Optional[str]:
    """Extract the full definition (signature + balanced {...} body) of func_name."""
    clean = strip_comments_preserve_len(src)
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start()
        line_start = clean.rfind("\n", 0, pos) + 1
        prefix = clean[line_start:pos]
        prefix_clean = re.sub(r"__attribute__\s*\(\([^)]*\)\)", "", prefix)
        prefix_clean = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", prefix_clean)
        prefix_no_scope = prefix_clean.replace("::", "")
        if any(tok in prefix_no_scope for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
            continue
        if re.search(r"\b(if|while|for|switch|else)\b", prefix_no_scope):
            continue
        # Match balanced (...) for parameter list.
        i = m.end() - 1
        depth = 0
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        # Skip trailing qualifiers (const, noexcept, override, -> ret, etc.) until '{' or ';'.
        j = i
        while j < n and clean[j] not in ("{", ";"):
            j += 1
        if j >= n or clean[j] != "{":
            continue
        # Balance {...}
        bdepth = 0
        k = j
        while k < n:
            if clean[k] == "{":
                bdepth += 1
            elif clean[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    return src[line_start : k + 1]
            k += 1
    return None


def strip_body_comments(code: str) -> str:
    return strip_comments_preserve_len(code)


# ---------------------------------------------------------------------------
# Pure Audits (Invoked on BOTH live repository files AND synthetic mutants!)
# ---------------------------------------------------------------------------

def audit_r1_compat_header(hdr_text: str) -> List[str]:
    errs: List[str] = []
    hip_dev, e1 = preprocess_branches(hdr_text, MODES["HIP_DEVICE"])
    hip_host, e2 = preprocess_branches(hdr_text, {
        "STRATA_USE_HIP": 1, "__HIPCC__": 1, "__HIP_PLATFORM_AMD__": 1
    })
    musa_dev, e3 = preprocess_branches(hdr_text, MODES["MUSA_DEVICE"])
    cuda_host, e4 = preprocess_branches(hdr_text, MODES["CUDA_CXX_HOST"])
    for mode_name, pe in (("HIP_DEVICE", e1), ("HIP_HOST", e2), ("MUSA_DEVICE", e3), ("CUDA_HOST", e4)):
        if pe:
            errs.append(f"R1_PP_IMBALANCE[{mode_name}]: {pe}")

    # 1. HERD_GLOBAL_PTR contract across modes
    dev_c = strip_body_comments(hip_dev)
    host_c = strip_body_comments(hip_host)
    musa_c = strip_body_comments(musa_dev)
    cuda_c = strip_body_comments(cuda_host)

    m_dev_gp = re.search(r"#\s*define\s+HERD_GLOBAL_PTR\s*\(\s*T\s*\)\s*(.+)", dev_c)
    if not m_dev_gp:
        errs.append("R1_GLOBAL_PTR_MISSING_HIP_DEV: HERD_GLOBAL_PTR(T) not defined under HIP_DEVICE")
    else:
        rhs = m_dev_gp.group(1)
        if not re.search(r"__attribute__\s*\(\(\s*address_space\s*\(\s*1\s*\)\s*\)\)", rhs):
            errs.append("R1_GLOBAL_PTR_NO_AS1: HERD_GLOBAL_PTR(T) under HIP_DEVICE must expand with __attribute__((address_space(1)))")

    for mode_name, body in (("HIP_HOST", host_c), ("MUSA_DEVICE", musa_c), ("CUDA_HOST", cuda_c)):
        m_gp = re.search(r"#\s*define\s+HERD_GLOBAL_PTR\s*\(\s*T\s*\)\s*(.+)", body)
        if not m_gp:
            errs.append(f"R1_GLOBAL_PTR_MISSING[{mode_name}]: HERD_GLOBAL_PTR(T) must be defined as T*")
        elif "address_space" in m_gp.group(1):
            errs.append(f"R1_GLOBAL_PTR_LEAK_AS1[{mode_name}]: address_space(1) leaked into non-HIP-device mode")

    # 2. shfl_xor_sync ds_swizzle specialization
    fn = extract_function_def(hip_dev, "shfl_xor_sync")
    if not fn:
        errs.append("R1_SHFL_XOR_MISSING: shfl_xor_sync not found in herd_rocm_compat.cuh under HIP_DEVICE")
    else:
        fc = strip_body_comments(fn)
        if "__builtin_amdgcn_ds_swizzle" not in fc and "__builtin_amdgcn_ds_swizzle" not in dev_c:
            errs.append("R1_DS_SWIZZLE_MISSING: shfl_xor_sync must emit __builtin_amdgcn_ds_swizzle for gfx1030")
        swiz_scope = fc if "__builtin_amdgcn_ds_swizzle" in fc else dev_c
        if "sizeof(T) == 4" not in re.sub(r"\s+", " ", swiz_scope):
            errs.append("R1_DS_SWIZZLE_NO_SIZE4_GUARD: shfl_xor_sync must guard 32-bit sizeof(T) == 4")
        if "__builtin_constant_p" not in swiz_scope:
            errs.append("R1_DS_SWIZZLE_NO_CONST_GUARD: shfl_xor_sync must guard constant lane_mask/width with __builtin_constant_p")
        if "__shfl_xor(" not in fc:
            errs.append("R1_DS_SWIZZLE_NO_FALLBACK: shfl_xor_sync must retain __shfl_xor fallback for dynamic/non-32 widths")
        # Verify XOR bitmode formula: either formula `(k << 10) | 0x1f` / `(lane_mask << 10) | 0x1f`
        # or all 5 exact constants 0x041f, 0x081f, 0x101f, 0x201f, 0x401f (1055, 2079, 4127, 8223, 16415).
        has_formula = bool(
            re.search(r"\(\s*(?:lane_mask|k|m|1|2|4|8|16)\s*<<\s*10\s*\)\s*\|\s*(?:0x0*1f|31)\b", swiz_scope, re.IGNORECASE)
        )
        hex_consts = {
            int(x, 16) for x in re.findall(r"\b0x[0-9a-fA-F]+\b", swiz_scope)
        } | {
            int(x) for x in re.findall(r"\b(1055|2079|4127|8223|16415)\b", swiz_scope)
        }
        expected_swiz = {0x041F, 0x081F, 0x101F, 0x201F, 0x401F}
        # Also detect poisoned wrong-mask constants like | 0x00 or << 8 or | 0x10
        if re.search(r"<<\s*(?:8|9|11|12)\s*\)\s*\|\s*0x1f", swiz_scope, re.IGNORECASE) or re.search(
            r"<<\s*10\s*\)\s*\|\s*(?:0x0*0|0x0*1e|0x0*0f|0)\b", swiz_scope, re.IGNORECASE
        ):
            errs.append("R1_DS_SWIZZLE_WRONG_MASK: invalid RDNA2 ds_swizzle XOR bitmode constant")
        elif not has_formula and not expected_swiz.issubset(hex_consts):
            errs.append(
                "R1_DS_SWIZZLE_WRONG_MASK: missing RDNA2 XOR bitmode encoding ((lane_mask << 10) | 0x1f or 0x041f..0x401f)"
            )
        # Ensure all 5 power-of-2 masks 1, 2, 4, 8, 16 are covered when using explicit switch/cases
        if "switch" in swiz_scope:
            cases = {int(c) for c in re.findall(r"\bcase\s+(\d+)\s*:", swiz_scope)}
            if not {1, 2, 4, 8, 16}.issubset(cases):
                errs.append(f"R1_DS_SWIZZLE_INCOMPLETE_CASES: switch covers {sorted(cases)}, expected {{1,2,4,8,16}}")

    return errs


def audit_r2_route_top8(hdr_text: str, hip_text: str) -> List[str]:
    errs: List[str] = []
    # 1. Header signature backwards-compatible default parity_rank = -1
    hdr_hip, eh = preprocess_branches(hdr_text, MODES["HIP_CXX_HOST"])
    if eh:
        errs.append(f"R2_HDR_PP_IMBALANCE: {eh}")
    hdr_c = strip_body_comments(hdr_hip)
    if not re.search(
        r"\bbool\s+musa_route_top8\s*\([^;]*int\s+parity_rank\s*=\s*-1\s*\)\s*;",
        hdr_c,
        re.DOTALL,
    ):
        errs.append("R2_HDR_MISSING_DEFAULT_PARITY: grouped.hpp musa_route_top8 must declare `int parity_rank = -1`")

    # 2. Preprocess grouped.hip in HIP_DEVICE and MUSA_DEVICE
    g_hip_dev, e1 = preprocess_branches(hip_text, MODES["HIP_DEVICE"])
    g_hip_host, e2 = preprocess_branches(hip_text, MODES["HIP_CXX_HOST"])
    g_musa_dev, e3 = preprocess_branches(hip_text, MODES["MUSA_DEVICE"])
    for nm, pe in (("HIP_DEVICE", e1), ("HIP_CXX_HOST", e2), ("MUSA_DEVICE", e3)):
        if pe:
            errs.append(f"R2_HIP_PP_IMBALANCE[{nm}]: {pe}")

    # 3. Host wrapper launch config in HIP vs MUSA
    w_hip = extract_function_def(g_hip_host, "musa_route_top8")
    if not w_hip:
        errs.append("R2_ROUTE_WRAPPER_MISSING_HIP: musa_route_top8 missing in grouped.hip under HIP")
    else:
        wc = strip_body_comments(w_hip)
        if not re.search(r"int\s+parity_rank", wc.split("{", 1)[0]):
            errs.append("R2_ROUTE_WRAPPER_NO_PARITY_PARAM: musa_route_top8 missing parity_rank parameter")
        if not (
            re.search(r"musa_route_top8_kernel\s*<<<[^;]*,\s*(?:dim3\s*\(\s*)?32u?\s*\)?\s*,", wc)
            or (
                re.search(r"\bkThreads\s*=\s*32u?\s*;", wc)
                and re.search(r"musa_route_top8_kernel\s*<<<[^;]*,\s*kThreads\s*,", wc)
            )
        ):
            errs.append("R2_ROUTE_HIP_NOT_WAVE32_LAUNCH: HIP musa_route_top8 must launch 32 threads (1 Wave32)")

    w_musa = extract_function_def(g_musa_dev, "musa_route_top8")
    if not w_musa:
        errs.append("R2_ROUTE_WRAPPER_MISSING_MUSA: musa_route_top8 missing under MUSA")
    else:
        wmc = strip_body_comments(w_musa)
        if not (
            re.search(r"musa_route_top8_kernel\s*<<<[^;]*,\s*(?:dim3\s*\(\s*)?128u?\s*\)?\s*,", wmc)
            or (
                re.search(r"\bkThreads\s*=\s*128u?\s*;", wmc)
                and re.search(r"musa_route_top8_kernel\s*<<<[^;]*,\s*kThreads\s*,", wmc)
            )
        ):
            errs.append("R2_ROUTE_MUSA_LAUNCH_REGRESSION: MUSA musa_route_top8 must retain 128-thread launch")

    # 4. HIP device kernel: 0 __syncthreads(), Wave32 shuffle, global-softmax-before-parity ordering!
    k_hip = extract_function_def(g_hip_dev, "musa_route_top8_kernel")
    if not k_hip:
        errs.append("R2_ROUTE_KERNEL_MISSING_HIP: musa_route_top8_kernel missing under HIP_DEVICE")
    else:
        kc = strip_body_comments(k_hip)
        sig = kc.split("{", 1)[0]
        if "parity_rank" not in sig:
            errs.append("R2_ROUTE_KERNEL_NO_PARITY_PARAM: musa_route_top8_kernel missing parity_rank parameter")
        sync_cnt = len(re.findall(r"\b__syncthreads\s*\(", kc))
        if sync_cnt != 0:
            errs.append(f"R2_ROUTE_HIP_NONZERO_BARRIERS: HIP Wave32 musa_route_top8_kernel has {sync_cnt} __syncthreads() (must be 0)")
        if "__shfl_xor_sync" not in kc and "__builtin_amdgcn_ds_swizzle" not in kc and "__shfl_xor(" not in kc:
            errs.append("R2_ROUTE_HIP_NO_WAVE32_SHFL: HIP musa_route_top8_kernel must use Wave32 shuffle/ds_swizzle")
        if "6.103515625e-5f" not in kc:
            errs.append("R2_ROUTE_HIP_MISSING_DENOM_FLOOR: missing exact 6.103515625e-5f softmax floor")

        # Critical anti-shortcut ordering check: parity_rank MUST NOT appear before denom / softmax!
        body = kc.split("{", 1)[1]
        pos_denom = body.find("6.103515625e-5f")
        pos_parity = body.find("parity_rank")
        if pos_parity < 0:
            errs.append("R2_ROUTE_HIP_UNUSED_PARITY: parity_rank never applied in HIP musa_route_top8_kernel")
        elif pos_denom >= 0 and pos_parity < pos_denom:
            errs.append(
                "R2_ROUTE_PARITY_BEFORE_SOFTMAX: parity_rank checked BEFORE global softmax denom "
                "(corrupts global normalization denominator!)"
            )
        if not re.search(r"&\s*1\s*\)\s*!=\s*parity_rank", body):
            errs.append("R2_ROUTE_PARITY_EXPR_MISSING: expected `((... & 1) != parity_rank)` inline parity mask")
        if "-1" not in body[max(0, pos_parity):] or "0.0f" not in body[max(0, pos_parity):]:
            errs.append("R2_ROUTE_PARITY_NO_SENTINEL_WRITE: masked slots must write id=-1 and w=0.0f")

    # 5. MUSA device kernel preservation + parity support
    k_musa = extract_function_def(g_musa_dev, "musa_route_top8_kernel")
    if not k_musa:
        errs.append("R2_ROUTE_KERNEL_MISSING_MUSA: musa_route_top8_kernel missing under MUSA_DEVICE")
    else:
        kmc = strip_body_comments(k_musa)
        if "__shared__ uint64_t sk[128]" not in kmc:
            errs.append("R2_ROUTE_MUSA_SMEM_REGRESSION: MUSA musa_route_top8_kernel lost 128T SMEM tree")
        m_body = kmc.split("{", 1)[1]
        m_denom = m_body.find("6.103515625e-5f")
        m_parity = m_body.find("parity_rank")
        if m_parity < 0:
            errs.append("R2_ROUTE_MUSA_UNUSED_PARITY: MUSA musa_route_top8_kernel must also apply parity_rank")
        elif m_denom >= 0 and m_parity < m_denom:
            errs.append("R2_ROUTE_MUSA_PARITY_BEFORE_SOFTMAX: MUSA parity_rank checked before global softmax denom")

    return errs


def audit_r3_rdna2_kernels(repack_text: str, u4_text: str, gr_asym_text: str) -> List[str]:
    errs: List[str] = []

    # --- A. imma_repack.hip: exec_c64_fw256_tile_2048 (Wave R4 reverted negative-ROI #pragma unroll 1 on RDNA2) ---
    rp_hip, e1 = preprocess_branches(repack_text, MODES["HIP_DEVICE"])
    rp_musa, e2 = preprocess_branches(repack_text, MODES["MUSA_DEVICE"])
    if e1:
        errs.append(f"R3_REPACK_PP_IMBALANCE[HIP]: {e1}")
    if e2:
        errs.append(f"R3_REPACK_PP_IMBALANCE[MUSA]: {e2}")
    fn_exec = extract_function_def(rp_hip, "exec_c64_fw256_tile_2048")
    if not fn_exec:
        errs.append("R3_REPACK_EXEC_MISSING: exec_c64_fw256_tile_2048 not found under HIP_DEVICE")
    else:
        ec = strip_body_comments(fn_exec)
        u1_hits = re.findall(r"#\s*pragma\s+unroll\s+1\b", ec)
        if u1_hits:
            errs.append(
                f"R3_REPACK_FORBIDDEN_UNROLL1: exec_c64_fw256_tile_2048 under HIP_DEVICE still has {len(u1_hits)} "
                "`#pragma unroll 1` directives (reverted in Wave R4 after rocprofv3 proved 19.2us->24.8us regression)"
            )
        for bound in ("k128", "k64"):
            if not re.search(rf"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*{bound}\b", ec):
                errs.append(f"R3_REPACK_LOOP_MISSING_{bound.upper()}: kt < {bound} loop missing in exec_c64_fw256_tile_2048")

    # --- B. imma_u4_experts.hip ---
    u4_hip, e3 = preprocess_branches(u4_text, MODES["HIP_DEVICE"])
    u4_musa, e4 = preprocess_branches(u4_text, MODES["MUSA_DEVICE"])
    if e3:
        errs.append(f"R3_U4_PP_IMBALANCE[HIP]: {e3}")
    if e4:
        errs.append(f"R3_U4_PP_IMBALANCE[MUSA]: {e4}")

    # B1. HERD_GLOBAL_PTR in all 3 indirect-expert-pointer MoE kernels
    for kname in (
        "imma_u4_moe_decode_gu_sk2_256_kernel",
        "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel",
        "imma_u4_moe_decode_down_zerosync_combine_kernel",
    ):
        kf = extract_function_def(u4_hip, kname)
        if not kf:
            errs.append(f"R3_U4_KERNEL_MISSING[{kname}]: not found under HIP_DEVICE")
        else:
            kfc = strip_body_comments(kf)
            if "HERD_GLOBAL_PTR" not in kfc:
                errs.append(f"R3_U4_MISSING_GLOBAL_PTR[{kname}]: indirect expert weight loads must use HERD_GLOBAL_PTR")

    # B2. u4_down_warp_dot: 0 barriers, exact masks {1,2,8,16}, NEVER mask 4!
    fn_dot_hip = extract_function_def(u4_hip, "u4_down_warp_dot")
    if not fn_dot_hip:
        errs.append("R3_U4_WARP_DOT_MISSING_HIP: u4_down_warp_dot missing under HIP_DEVICE")
    else:
        dc = strip_body_comments(fn_dot_hip)
        syncs = len(re.findall(r"\b__syncthreads\s*\(", dc))
        if syncs != 0:
            errs.append(f"R3_U4_WARP_DOT_HIP_BARRIER: u4_down_warp_dot under HIP_DEVICE has {syncs} __syncthreads() (must be 0)")
        if "s_dot[" in dc:
            errs.append("R3_U4_WARP_DOT_HIP_USES_SDOT: u4_down_warp_dot under HIP_DEVICE must not touch s_dot SMEM")
        masks = {
            int(m)
            for m in re.findall(r"__shfl_xor_sync\s*\([^,]+,\s*[^,]+,\s*(\d+)\s*[,)]", dc)
        } | {
            int(m)
            for m in re.findall(r"__shfl_xor\s*\([^,]+,\s*(\d+)\s*[,)]", dc)
        }
        if 4 in masks:
            errs.append(
                "R3_U4_WARP_DOT_WRONG_MASK4: mask 4 mixes the two distinct columns owned by one warp (bit 2 selects column!)"
            )
        if masks != {1, 2, 8, 16}:
            errs.append(
                f"R3_U4_WARP_DOT_BAD_MASKS: expected exact shuffle masks {{1, 2, 8, 16}}, got {sorted(masks)}"
            )

    fn_dot_musa = extract_function_def(u4_musa, "u4_down_warp_dot")
    if not fn_dot_musa or "s_dot[tid]" not in strip_body_comments(fn_dot_musa):
        errs.append("R3_U4_WARP_DOT_MUSA_REGRESSION: MUSA u4_down_warp_dot lost 0-shfl s_dot SMEM path")

    # B3. u3_quant_h512_256t & u4_block_{max,sum}_{128_smem,256_smem128}
    fn_u3q_hip = extract_function_def(u4_hip, "u3_quant_h512_256t")
    if not fn_u3q_hip:
        errs.append("R3_U3_QUANT_MISSING_HIP: u3_quant_h512_256t missing under HIP_DEVICE")
    else:
        qc = strip_body_comments(fn_u3q_hip)
        qsync = len(re.findall(r"\b__syncthreads\s*\(", qc))
        if qsync > 4:
            errs.append(f"R3_U3_QUANT_TOO_MANY_BARRIERS: u3_quant_h512_256t under HIP_DEVICE has {qsync} barriers (expected <= 4)")
        if "__shfl_xor_sync" not in qc and "__shfl_xor(" not in qc:
            errs.append("R3_U3_QUANT_NO_WAVE32_SHFL: u3_quant_h512_256t under HIP_DEVICE must use Wave32 shuffle")
        if re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*32\s*;", qc):
            errs.append("R3_U3_QUANT_SERIAL_SMEM_LOOP: u3_quant_h512_256t under HIP_DEVICE retained 32-iter serial SMEM loop")

    fn_u3q_musa = extract_function_def(u4_musa, "u3_quant_h512_256t")
    if not fn_u3q_musa or len(re.findall(r"\b__syncthreads\s*\(", strip_body_comments(fn_u3q_musa))) < 6:
        errs.append("R3_U3_QUANT_MUSA_REGRESSION: MUSA u3_quant_h512_256t lost 0-shfl SMEM reduction")

    for hname in (
        "u4_block_max_128_smem",
        "u4_block_sum_128_smem",
        "u4_block_max_256_smem128",
        "u4_block_sum_256_smem128",
    ):
        fh = extract_function_def(u4_hip, hname)
        if not fh:
            errs.append(f"R3_U4_BLOCK_RED_MISSING[{hname}]: missing under HIP_DEVICE")
        else:
            fhc = strip_body_comments(fh)
            if "__shfl_xor_sync" not in fhc and "__shfl_xor(" not in fhc:
                errs.append(f"R3_U4_BLOCK_RED_NO_SHFL[{hname}]: must use Wave32 shuffle under HIP_DEVICE")
            bsync = len(re.findall(r"\b__syncthreads\s*\(", fhc))
            if bsync > 2:
                errs.append(f"R3_U4_BLOCK_RED_BARRIERS[{hname}]: {bsync} barriers under HIP_DEVICE (expected <= 2)")
        fm = extract_function_def(u4_musa, hname)
        if not fm or "__shfl_xor" in strip_body_comments(fm):
            errs.append(f"R3_U4_BLOCK_RED_MUSA_REGRESSION[{hname}]: MUSA 0-shfl path broken or polluted with shfl")

    # B4. gu_sk2_256 INLINE_TOP8 Wave32 under HIP, 128T SMEM preserved under MUSA
    gu_hip = extract_function_def(u4_hip, "imma_u4_moe_decode_gu_sk2_256_kernel")
    if gu_hip:
        guc = strip_body_comments(gu_hip)
        m_inl_hdr = re.search(r"if\s+constexpr\s*\(\s*INLINE_TOP8\s*\)\s*\{", guc)
        ib = None
        if m_inl_hdr:
            depth = 1
            pos = m_inl_hdr.end()
            while pos < len(guc) and depth > 0:
                if guc[pos] == "{":
                    depth += 1
                elif guc[pos] == "}":
                    depth -= 1
                pos += 1
            if depth == 0:
                ib = guc[m_inl_hdr.end() : pos - 1]
        if ib is None:
            errs.append("R3_U4_GU_INLINE_TOP8_MISSING: INLINE_TOP8 block missing in gu_sk2_256 under HIP_DEVICE")
        else:
            if "sm.top8.sk[tid + 32]" in ib or "sm.top8.sk[tid + 64]" in ib:
                errs.append("R3_U4_GU_INLINE_TOP8_STILL_SMEM_TREE: HIP gu_sk2_256 INLINE_TOP8 retained 128T SMEM tree")
            if "__shfl_xor_sync" not in ib and "__shfl_xor(" not in ib:
                errs.append("R3_U4_GU_INLINE_TOP8_NO_SHFL: HIP gu_sk2_256 INLINE_TOP8 must use Wave32 shuffle")
            # At most 2 barriers (e.g. 1 broadcast + optional else branch), never 5+ inside loop!
            if len(re.findall(r"\b__syncthreads\s*\(", ib)) > 3:
                errs.append("R3_U4_GU_INLINE_TOP8_TOO_MANY_BARRIERS: HIP INLINE_TOP8 has >3 __syncthreads()")

    # --- C. imma_gr_u4_asym.hip ---
    gr_hip, e5 = preprocess_branches(gr_asym_text, MODES["HIP_DEVICE"])
    gr_musa, e6 = preprocess_branches(gr_asym_text, MODES["MUSA_DEVICE"])
    if e5:
        errs.append(f"R3_GR_ASYM_PP_IMBALANCE[HIP]: {e5}")
    if e6:
        errs.append(f"R3_GR_ASYM_PP_IMBALANCE[MUSA]: {e6}")

    fn_bmax = extract_function_def(gr_hip, "gr_asym_block_max_256_smem")
    if not fn_bmax:
        errs.append("R3_GR_ASYM_BMAX_MISSING: gr_asym_block_max_256_smem missing under HIP_DEVICE")
    else:
        bc = strip_body_comments(fn_bmax)
        if "__shfl_xor_sync" not in bc and "__shfl_xor(" not in bc:
            errs.append("R3_GR_ASYM_BMAX_NO_SHFL: gr_asym_block_max_256_smem must use Wave32 shuffle under HIP_DEVICE")
        if len(re.findall(r"\b__syncthreads\s*\(", bc)) > 2:
            errs.append("R3_GR_ASYM_BMAX_BARRIERS: gr_asym_block_max_256_smem has >2 barriers under HIP_DEVICE")

    for rname in (
        "gr_asym_reduce4_f_smem",
        "gr_asym_reduce4_f_pair_smem",
        "gr_asym_reduce4_u_smem",
        "gr_asym_reduce4_u_pair_smem",
    ):
        rf = extract_function_def(gr_hip, rname)
        if not rf:
            errs.append(f"R3_GR_ASYM_RED4_MISSING[{rname}]: missing under HIP_DEVICE")
        else:
            rc = strip_body_comments(rf)
            rs = len(re.findall(r"\b__syncthreads\s*\(", rc))
            if rs != 0:
                errs.append(f"R3_GR_ASYM_RED4_BARRIER[{rname}]: {rs} __syncthreads() under HIP_DEVICE (must be 0)")
            rmasks = {
                int(m) for m in re.findall(r"__shfl_xor_sync\s*\([^,]+,\s*[^,]+,\s*(\d+)\s*[,)]", rc)
            } | {
                int(m) for m in re.findall(r"__shfl_xor\s*\([^,]+,\s*(\d+)\s*[,)]", rc)
            }
            if not {1, 2}.issubset(rmasks):
                errs.append(f"R3_GR_ASYM_RED4_BAD_MASKS[{rname}]: expected shuffle masks {{1, 2}}, got {sorted(rmasks)}")
        rfm = extract_function_def(gr_musa, rname)
        if not rfm or "__syncthreads" not in strip_body_comments(rfm):
            errs.append(f"R3_GR_ASYM_RED4_MUSA_REGRESSION[{rname}]: MUSA SMEM path broken")

    return errs


def audit_r4_seams(seams_text: str) -> List[str]:
    errs: List[str] = []
    hip_host, e1 = preprocess_branches(seams_text, MODES["HIP_CXX_HOST"])
    hip_min, e2 = preprocess_branches(seams_text, MODES["HIP_MINIMAL"])
    musa_host, e3 = preprocess_branches(seams_text, MODES["MUSA_CXX_HOST"])
    cuda_host, e4 = preprocess_branches(seams_text, MODES["CUDA_CXX_HOST"])
    for nm, pe in (
        ("HIP_CXX_HOST", e1),
        ("HIP_MINIMAL", e2),
        ("MUSA_CXX_HOST", e3),
        ("CUDA_CXX_HOST", e4),
    ):
        if pe:
            errs.append(f"R4_SEAMS_PP_IMBALANCE[{nm}]: {pe}")

    hip_c = strip_body_comments(hip_host)
    musa_c = strip_body_comments(musa_host)
    cuda_c = strip_body_comments(cuda_host)

    # 1. All 5 GDN O-07 exports present in HIP_CXX_HOST, default-OFF gated, 0 MUSA-only leakage
    for exp in GDN_O07_EXPORTS:
        fn = extract_function_def(hip_host, exp)
        if not fn:
            errs.append(f"R4_GDN_O07_EXPORT_MISSING[{exp}]: not defined in HIP_CXX_HOST")
            continue
        fc = strip_body_comments(fn)
        sig, body = fc.split("{", 1)
        if 'visibility("default")' not in sig and 'extern "C"' not in sig:
            errs.append(f"R4_GDN_O07_NO_VISIBILITY[{exp}]: missing extern \"C\" / visibility(\"default\")")
        # Default-OFF zero-regression gate at function entry
        head = body[:360]
        if not re.search(r"if\s*\(\s*!\s*imma_repack_active\s*\(\s*\)\s*\)\s*return\s+false\s*;", head):
            errs.append(
                f"R4_GDN_O07_MISSING_REPACK_GATE[{exp}]: HIP entry must fail-closed with "
                "`if (!imma_repack_active()) return false;`"
            )
        if "tp2_lookup_dense" in body:
            errs.append(f"R4_GDN_O07_LEAKS_TP2_LOOKUP[{exp}]: MUSA-only tp2_lookup_dense leaked into HIP")
        if "g_packed_dparity" in body:
            errs.append(f"R4_GDN_O07_LEAKS_DPARITY[{exp}]: MUSA-only g_packed_dparity leaked into HIP")

    # Global zero-leakage check in HIP_CXX_HOST
    for forbidden in (
        ("herd_musa_pre_engine_destroy", "R4_HIP_LEAKS_MUSA_DESTROY"),
        ("tp2_lookup_dense", "R4_HIP_LEAKS_TP2_LOOKUP"),
        ("g_packed_dparity", "R4_HIP_LEAKS_DPARITY"),
    ):
        if re.search(rf"\b{forbidden[0]}\b", hip_c):
            errs.append(f"{forbidden[1]}: `{forbidden[0]}` leaked into HIP_CXX_HOST")
    if "herd_musa_pre_engine_destroy" not in musa_c:
        errs.append("R4_MUSA_DESTROY_REGRESSION: herd_musa_pre_engine_destroy missing in MUSA_CXX_HOST")
    if "herd_imma_gdn_mixed2_conv_gates_r1" in cuda_c:
        errs.append("R4_CUDA_POLLUTION: GDN O-07 export leaked into CUDA_CXX_HOST")

    # 2. Fused musa_route_top8 inline parity_rank in moe_card & q4_route_card (no redundant filter on hit, fallback preserved!)
    for fname in ("moe_card", "q4_route_card"):
        fn = extract_function_def(hip_host, fname)
        if not fn:
            errs.append(f"R4_ROUTE_FN_MISSING[{fname}]: not found in HIP_CXX_HOST")
            continue
        fc = strip_body_comments(fn)
        # Find musa_route_top8 call(s) that operate with tp2 context
        calls = list(re.finditer(r"gm::musa_route_top8\s*\(([^;]*)\)", fc, re.DOTALL))
        if not calls:
            errs.append(f"R4_ROUTE_NO_MUSA_ROUTE_TOP8[{fname}]: missing gm::musa_route_top8 call")
            continue
        passed_parity = any(len(c.group(1).split(",")) >= 7 for c in calls)
        if not passed_parity:
            errs.append(
                f"R4_ROUTE_NOT_INLINE_PARITY[{fname}]: gm::musa_route_top8 must pass 7th parity_rank argument"
            )
        # Ensure we do NOT follow a fused musa_route_top8 hit with a redundant sym_tp2_filter_parity_ids
        first_call = calls[0]
        after_call = fc[first_call.end() : first_call.end() + 260]
        # Slice up to the fallback call (route_card / original_q4_route_card)
        fb_m = re.search(r"(?:original_q4_route_card|e->route_card)\s*\(", after_call)
        pre_fb = after_call[: fb_m.start()] if fb_m else after_call
        if "sym_tp2_filter_parity_ids" in pre_fb:
            errs.append(
                f"R4_ROUTE_REDUNDANT_PARITY_FILTER[{fname}]: redundant sym_tp2_filter_parity_ids still launched after fused musa_route_top8"
            )
        # Fallback path MUST still call sym_tp2_filter_parity_ids for safety!
        if fname == "q4_route_card":
            m_orig = re.search(r"original_q4_route_card\s*\([^;]*;(.*)", fc, re.DOTALL)
            if not m_orig or "sym_tp2_filter_parity_ids" not in m_orig.group(1):
                errs.append("R4_Q4_ROUTE_FALLBACK_LOST_PARITY: fallback original_q4_route_card path lost sym_tp2_filter_parity_ids")
        else:
            m_fb = re.search(r"e->route_card\s*\([^;]*;(.{0,320})", fc, re.DOTALL)
            if not m_fb or "sym_tp2_filter_parity_ids" not in m_fb.group(1):
                errs.append("R4_MOE_CARD_FALLBACK_LOST_PARITY: fallback e->route_card path lost sym_tp2_filter_parity_ids")

    # 3. Sym-TP2 3-step w=4 MTP: sym_tp2_draft_batch_pair + rocm_sym_tp2_draft
    fn_dbp = extract_function_def(hip_host, "sym_tp2_draft_batch_pair")
    if not fn_dbp:
        errs.append("R4_DRAFT_BATCH_PAIR_MISSING: sym_tp2_draft_batch_pair not found in HIP_CXX_HOST")
    else:
        dbc = strip_body_comments(fn_dbp)
        sig, body = dbc.split("{", 1)
        if not re.search(r"int\s+step_i\s*=\s*0\s*,\s*bool\s+save_own\s*=\s*false", sig):
            errs.append(
                "R4_DRAFT_BATCH_BAD_SIG: sym_tp2_draft_batch_pair must add `int step_i = 0, bool save_own = false`"
            )
        if not re.search(r"step_i\s*<\s*0", body) or not re.search(r"step_i\s*>\s*0\s*&&\s*m\s*!=\s*1", body):
            errs.append(
                "R4_DRAFT_BATCH_MISSING_STEP_GUARD: must reject step_i < 0 and (step_i > 0 && m != 1)"
            )
        if not re.search(r"e0->pos_\s*\+\s*step_i", body):
            errs.append("R4_DRAFT_BATCH_NO_POS_OFFSET: pos_arr[k] must advance as e0->pos_ + step_i")
        if "draft_h_floats()" not in body or not (
            re.search(r"step_i\s*==\s*0\s*\)?\s*\?[^;]*draft_h_floats\s*\(\s*\)", body)
            or re.search(r"step_i\s*>\s*0\s*\)?\s*\?[^;:]*draft_h_floats\s*\(\s*\)", body)
            or re.search(r"if\s*\(\s*step_i\s*==\s*0\s*\)[^{;]*\{?[^}]*seq_state[^}]*\}?\s*else[^{;]*\{?[^}]*draft_h_floats\s*\(\s*\)", body, re.DOTALL)
        ):
            errs.append(
                "R4_DRAFT_BATCH_NO_OWN_INPUT: step_i > 0 must read own state `e->hn_ + e->draft_h_floats()`"
            )
        # save_own copy2(r_, hn_ + dh) MUST lie strictly between layer_tail and gr_read(d_hc_head_)
        p_tail = body.find("layer_tail(")
        p_head = body.find("d_hc_head_")
        if p_tail < 0 or p_head < 0 or p_tail >= p_head:
            errs.append("R4_DRAFT_BATCH_BAD_BODY_ORDER: cannot locate layer_tail -> d_hc_head_ span")
        else:
            between = body[p_tail:p_head]
            if "save_own" not in between or "copy2(" not in between or "q4->hn_" not in between:
                errs.append(
                    "R4_DRAFT_BATCH_MISSING_SAVE_OWN: must copy2(q4->r_, q4->hn_ + dh, ...) when save_own "
                    "strictly after layer_tail and before gr_read(d_hc_head_)"
                )
        # Graph key make_dkey / fill_draft_key MUST include step_i and save_own
        m_dk = re.search(r"(?:make_dkey|fill_draft_key)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{(.*?)\};", body, re.DOTALL)
        if not m_dk:
            errs.append("R4_DRAFT_BATCH_NO_MAKE_DKEY: make_dkey/fill_draft_key lambda missing")
        else:
            dk = m_dk.group(1)
            if "step_i" not in dk:
                errs.append("R4_DRAFT_DKEY_MISSING_STEP_I: make_dkey must push step_i to avoid graph collision across steps")
            if "save_own" not in dk:
                errs.append("R4_DRAFT_DKEY_MISSING_SAVE_OWN: make_dkey must push save_own to avoid graph collision")
        # ahead_pos_ / ahead_tok_ MUST be guarded by `if (step_i == 0)` so chained steps NEVER clobber!
        p_ahead = body.find("ahead_pos_")
        if p_ahead < 0:
            errs.append("R4_DRAFT_BATCH_NO_AHEAD_UPDATE: ahead_pos_ update missing for step_i == 0")
        else:
            window_pre = body[max(0, p_ahead - 220) : p_ahead]
            if not re.search(r"if\s*\(\s*step_i\s*==\s*0\s*\)", window_pre):
                errs.append(
                    "R4_DRAFT_OVERWRITES_AHEAD_ON_CHAIN: ahead_pos_/ahead_tok_ update must be guarded by `if (step_i == 0)`"
                )

    fn_rd = extract_function_def(hip_host, "rocm_sym_tp2_draft")
    if not fn_rd:
        errs.append("R4_ROCM_DRAFT_MISSING: rocm_sym_tp2_draft not found in HIP_CXX_HOST")
    else:
        rdc = strip_body_comments(fn_rd)
        if re.search(r"\bi\s*!=\s*0\b", rdc):
            errs.append("R4_ROCM_DRAFT_STILL_REJECTS_GT0: rocm_sym_tp2_draft still hard-rejects `i != 0`")
        if not re.search(r"\bi\s*<\s*0\b", rdc):
            errs.append("R4_ROCM_DRAFT_MISSING_NEG_GUARD: rocm_sym_tp2_draft must reject `i < 0`")
        if not re.search(r"pos_\s*\+\s*i\s*>=\s*e->opt_\.max_context", rdc):
            errs.append("R4_ROCM_DRAFT_MISSING_CTX_GUARD: rocm_sym_tp2_draft must check `e->pos_ + i >= e->opt_.max_context`")
        if not re.search(r"save_own\s*=\s*\(?\s*e->opt_\.window\s*>\s*i\s*\+\s*2\s*\)?", rdc):
            errs.append("R4_ROCM_DRAFT_MISSING_SAVE_OWN_RULE: must set `save_own = (e->opt_.window > i + 2)`")
        if not re.search(r"sym_tp2_draft_batch_pair\s*\([^;]*,\s*i\s*,\s*save_own\s*\)", rdc):
            errs.append("R4_ROCM_DRAFT_NOT_PASSING_STEP_AND_SAVE: must pass `(..., i, save_own)` to sym_tp2_draft_batch_pair")

    return errs


# ---------------------------------------------------------------------------
# IEEE-754 Single-Precision Routing & Parity Oracle (Exact Hardware Simulator)
# ---------------------------------------------------------------------------

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _route_float_to_sortable_u32(f: float) -> int:
    # Canonicalize -0.0f -> +0.0f exactly like `f + 0.0f` in IEEE-754 RN.
    canon = _f32(_f32(f) + 0.0)
    u = _f32_bits(canon)
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def simulate_route_top8_128t_smem(
    logits: Sequence[float], n_expert: int, parity_rank: int
) -> Tuple[List[int], List[float]]:
    """Reference 128-thread SMEM tree algorithm (MUSA golden oracle)."""
    keys: List[int] = []
    vals: List[float] = []
    for eid in range(n_expert):
        v = _f32(logits[eid])
        k = (_route_float_to_sortable_u32(v) << 32) | (255 - eid)
        keys.append(k)
        vals.append(v)

    top_ids: List[int] = []
    top_vals: List[float] = []
    for _ in range(8):
        win_k = max(keys)
        win_id = 255 - (win_k & 0xFF)
        top_ids.append(win_id)
        top_vals.append(vals[win_id])
        keys[win_id] = 0

    exps = [_f32(math.exp(_f32(top_vals[j] - top_vals[0]))) for j in range(8)]
    s = _f32(_f32(_f32(exps[0] + exps[1]) + _f32(exps[2] + exps[3])) +
             _f32(_f32(exps[4] + exps[5]) + _f32(exps[6] + exps[7])))
    denom = max(s, _f32(6.103515625e-5))
    out_ids: List[int] = []
    out_w: List[float] = []
    for j in range(8):
        eid = top_ids[j]
        wt = _f32(exps[j] / denom)
        if parity_rank >= 0 and ((eid & 1) != parity_rank):
            out_ids.append(-1)
            out_w.append(0.0)
        else:
            out_ids.append(eid)
            out_w.append(wt)
    return out_ids, out_w


def simulate_route_top8_wave32_ds_swizzle(
    logits: Sequence[float], n_expert: int, parity_rank: int
) -> Tuple[List[int], List[float]]:
    """Exact 32-lane Wave32 register-resident + ds_swizzle XOR butterfly simulator."""
    lane_k = [[0] * 8 for _ in range(32)]
    lane_v = [[_f32(-3.4e38)] * 8 for _ in range(32)]
    for tid in range(32):
        for s in range(8):
            eid = tid + s * 32
            if eid < n_expert:
                v = _f32(logits[eid])
                lane_v[tid][s] = v
                lane_k[tid][s] = (_route_float_to_sortable_u32(v) << 32) | (255 - eid)

    my_id = [-1] * 32
    my_v = [0.0] * 32
    top0_v = 0.0

    for j in range(8):
        bk = [0] * 32
        bv = [_f32(-3.4e38)] * 32
        for tid in range(32):
            best_k = lane_k[tid][0]
            best_v = lane_v[tid][0]
            for s in range(1, 8):
                if lane_k[tid][s] > best_k:
                    best_k = lane_k[tid][s]
                    best_v = lane_v[tid][s]
            bk[tid] = best_k
            bv[tid] = best_v

        # Exact 5-step Wave32 XOR butterfly (ds_swizzle_b32 masks 16, 8, 4, 2, 1)
        for off in (16, 8, 4, 2, 1):
            nk = list(bk)
            nv = list(bv)
            for tid in range(32):
                peer = tid ^ off
                if bk[peer] > bk[tid]:
                    nk[tid] = bk[peer]
                    nv[tid] = bv[peer]
            bk, bv = nk, nv

        # All 32 lanes now hold the identical global winner
        win_k = bk[0]
        win_v = bv[0]
        assert all(x == win_k for x in bk)
        win_id = 255 - (win_k & 0xFF)
        if j == 0:
            top0_v = win_v
        my_id[j] = win_id
        my_v[j] = win_v
        owner = win_id & 31
        slot = win_id >> 5
        lane_k[owner][slot] = 0

    # 3-step Wave32 XOR sum across lanes 0..7 (masks 1, 2, 4 -> 0-ULP identical to ((e0+e1)+(e2+e3))+((e4+e5)+(e6+e7)))
    e = [_f32(math.exp(_f32(my_v[tid] - top0_v))) if tid < 8 else 0.0 for tid in range(32)]
    acc = list(e)
    for off in (1, 2, 4):
        nacc = list(acc)
        for tid in range(32):
            nacc[tid] = _f32(acc[tid] + acc[tid ^ off])
        acc = nacc
    denom = max(acc[0], _f32(6.103515625e-5))

    out_ids: List[int] = []
    out_w: List[float] = []
    for tid in range(8):
        eid = my_id[tid]
        wt = _f32(e[tid] / denom)
        if parity_rank >= 0 and ((eid & 1) != parity_rank):
            out_ids.append(-1)
            out_w.append(0.0)
        else:
            out_ids.append(eid)
            out_w.append(wt)
    return out_ids, out_w


def simulate_buggy_parity_before_softmax(
    logits: Sequence[float], n_expert: int, parity_rank: int
) -> Tuple[List[int], List[float]]:
    """Counterexample oracle: filtering parity BEFORE softmax corrupts weights."""
    masked = [
        logits[eid] if (parity_rank < 0 or (eid & 1) == parity_rank) else -1e38
        for eid in range(n_expert)
    ]
    return simulate_route_top8_128t_smem(masked, n_expert, -1)


# ---------------------------------------------------------------------------
# Canonical Golden Fixture & 18 Single-Fault Adversarial Mutants
# ---------------------------------------------------------------------------

def build_golden_fixtures() -> Dict[str, str]:
    compat = r"""
#pragma once
#include <cstdint>
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
#define HERD_GLOBAL_PTR(T) T __attribute__((address_space(1)))*
#else
#define HERD_GLOBAL_PTR(T) T*
#endif
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
namespace herd::rocm_compat {
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(unsigned, T val, int lane_mask, int width = 32) noexcept {
    if constexpr (sizeof(T) == 4) {
        if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && width == 32) {
            uint32_t u = 0;
            __builtin_memcpy(&u, &val, 4);
            switch (lane_mask) {
                case 1:  u = __builtin_amdgcn_ds_swizzle(u, (1 << 10) | 0x1f); break;
                case 2:  u = __builtin_amdgcn_ds_swizzle(u, (2 << 10) | 0x1f); break;
                case 4:  u = __builtin_amdgcn_ds_swizzle(u, (4 << 10) | 0x1f); break;
                case 8:  u = __builtin_amdgcn_ds_swizzle(u, (8 << 10) | 0x1f); break;
                case 16: u = __builtin_amdgcn_ds_swizzle(u, (16 << 10) | 0x1f); break;
                default: return __shfl_xor(val, lane_mask, width);
            }
            T out;
            __builtin_memcpy(&out, &u, 4);
            return out;
        }
    }
    return __shfl_xor(val, lane_mask, width);
}
}
#endif
"""

    grouped_hpp = r"""
#pragma once
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
bool musa_route_top8(const float* logits, int n_expert, int rows,
                     int32_t* ids, float* w, void* stream, int parity_rank = -1);
#endif
}
"""

    grouped_hip = r"""
#include "herd_rocm_compat.cuh"
__global__ void
#if defined(__HIP_DEVICE_COMPILE__)
__launch_bounds__(32)
#else
__launch_bounds__(128)
#endif
musa_route_top8_kernel(const float* __restrict__ logits, int n_expert,
                       int32_t* __restrict__ ids, float* __restrict__ w, int parity_rank) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    uint64_t k[8]; float v[8];
    for (int s = 0; s < 8; ++s) { k[s] = 0ULL; v[s] = -3.4e38f; }
    int32_t my_id = 0; float my_v = 0.0f; float top0_v = 0.0f;
    for (int j = 0; j < 8; ++j) {
        uint32_t hi = 0, lo = 0; float bv = 0.0f;
        hi = __shfl_xor_sync(0xffffffffu, hi, 16);
        lo = __shfl_xor_sync(0xffffffffu, lo, 8);
        bv = __shfl_xor_sync(0xffffffffu, bv, 1);
        (void)hi; (void)lo; (void)bv;
    }
    float e = (tid < 8) ? __expf(my_v - top0_v) : 0.0f;
    float sum = e;
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const float denom = fmaxf(sum, 6.103515625e-5f);
    if (tid < 8) {
        int32_t out_id = my_id;
        float out_w = e / denom;
        if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) { out_id = -1; out_w = 0.0f; }
        ids[row * 8 + tid] = out_id;
        w[row * 8 + tid] = out_w;
    }
#else
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ int32_t s_ti[8];
    __shared__ float s_e[8];
    __syncthreads();
    if (tid < 8) {
        const float denom = fmaxf(s_e[0], 6.103515625e-5f);
        int32_t out_id = s_ti[tid];
        float out_w = s_e[tid] / denom;
        if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) { out_id = -1; out_w = 0.0f; }
        ids[row * 8 + tid] = out_id;
        w[row * 8 + tid] = out_w;
    }
#endif
}
bool musa_route_top8(const float* logits, int n_expert, int rows,
                     int32_t* ids, float* w, void* stream, int parity_rank) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    musa_route_top8_kernel<<<unsigned(rows), 32, 0, static_cast<hipStream_t>(stream)>>>(
        logits, n_expert, ids, w, parity_rank);
#else
    musa_route_top8_kernel<<<unsigned(rows), 128, 0, static_cast<hipStream_t>(stream)>>>(
        logits, n_expert, ids, w, parity_rank);
#endif
    return true;
}
"""

    repack_hip = r"""
__device__ __forceinline__ void
exec_c64_fw256_tile_2048(bool is_u4, const void* base) {
    if (is_u4) {
        constexpr int k128 = 16;
        for (int kt = 0; kt < k128; ++kt) { (void)kt; }
    } else {
        constexpr int k64 = 32;
        for (int kt = 0; kt < k64; ++kt) { (void)kt; }
    }
}
"""

    u4_experts_hip = r"""
__device__ __forceinline__ float u4_block_max_128_smem(float v, U4Red128Smem& red, float* sw4) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((threadIdx.x & 31) == 0) sw4[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(sw4[0], sw4[1]), fmaxf(sw4[2], sw4[3]));
#else
    __syncthreads(); return v;
#endif
}
__device__ __forceinline__ uint32_t u4_block_sum_128_smem(uint32_t v, U4Red128Smem& red, uint32_t* sw4) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((threadIdx.x & 31) == 0) sw4[threadIdx.x >> 5] = v;
    __syncthreads();
    return (sw4[0] + sw4[1]) + (sw4[2] + sw4[3]);
#else
    __syncthreads(); return v;
#endif
}
__device__ __forceinline__ float u4_block_max_256_smem128(float v, U4Red128Smem& red, float* sw8) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    if ((threadIdx.x & 31) == 0) sw8[threadIdx.x >> 5] = v;
    __syncthreads();
    return sw8[0];
#else
    __syncthreads(); return v;
#endif
}
__device__ __forceinline__ uint32_t u4_block_sum_256_smem128(uint32_t v, U4Red128Smem& red, uint32_t* sw8) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if ((threadIdx.x & 31) == 0) sw8[threadIdx.x >> 5] = v;
    __syncthreads();
    return sw8[0];
#else
    __syncthreads(); return v;
#endif
}
template <bool INLINE_TOP8>
__global__ void imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* d_slots_layer) {
    if constexpr (INLINE_TOP8) {
#if defined(__HIP_DEVICE_COMPILE__)
        uint32_t x = __shfl_xor_sync(0xffffffffu, 0u, 16);
        (void)x;
        __syncthreads();
#else
        if (tid < 32) sm.top8.sk[tid] = sm.top8.sk[tid + 32];
        __syncthreads();
#endif
    } else {
        __syncthreads();
    }
    HERD_GLOBAL_PTR(const uint4) wg_u4 = reinterpret_cast<HERD_GLOBAL_PTR(const uint4)>(d_slots_layer[0]);
    (void)wg_u4;
}
__device__ __forceinline__ void u3_quant_h512_256t(const float* h_row_ptr, uint32_t* sh, float* s_wmax, uint32_t* s_wsum, int tid, bool pad65, float& out_hsc, uint32_t& out_shs0, uint32_t& out_shs1) {
#if defined(__HIP_DEVICE_COMPILE__)
    float am = 0.0f;
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    uint32_t lsum = 0u;
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    sh[tid >> 1] = 0u;
    __syncthreads();
#else
    __syncthreads(); __syncthreads(); __syncthreads();
    __syncthreads(); __syncthreads(); __syncthreads();
    for (int k = 0; k < 32; ++k) {}
    __syncthreads();
#endif
}
template <bool HAS_SHARED>
__global__ void imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* d_slots_layer) {
    HERD_GLOBAL_PTR(const uint4) wd_u4 = reinterpret_cast<HERD_GLOBAL_PTR(const uint4)>(d_slots_layer[0]);
    (void)wd_u4;
}
__device__ __forceinline__ uint32_t u4_down_warp_dot(uint4 w, const uint4* x, uint32_t* s_dot, int tid) {
    uint32_t a = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s_dot; (void)tid;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 8);
    a += __shfl_xor_sync(0xffffffffu, a, 16);
    return a;
#else
    s_dot[tid] = a;
    __syncthreads();
    uint32_t res = 0u;
    __syncthreads();
    return res;
#endif
}
template <int Rows>
__global__ void imma_u4_moe_decode_down_zerosync_combine_kernel(const void* const* d_slots_layer) {
    HERD_GLOBAL_PTR(const uint4) wp = reinterpret_cast<HERD_GLOBAL_PTR(const uint4)>(d_slots_layer[0]);
    (void)wp;
}
"""

    gr_asym_hip = r"""
__device__ __forceinline__ float gr_asym_block_max_256_smem(float v, float* s256, float* s_wmax) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    if ((threadIdx.x & 31) == 0) s_wmax[threadIdx.x >> 5] = v;
    __syncthreads();
    return s_wmax[0];
#else
    s256[threadIdx.x] = v; __syncthreads(); __syncthreads(); return s_wmax[0];
#endif
}
__device__ __forceinline__ void gr_asym_reduce4_f_smem(float& v, float* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    s256[threadIdx.x] = v; __syncthreads(); __syncthreads();
#endif
}
__device__ __forceinline__ void gr_asym_reduce4_f_pair_smem(float& a, float& b, float* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1); a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1); b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    s512[threadIdx.x] = a; __syncthreads(); __syncthreads();
#endif
}
__device__ __forceinline__ void gr_asym_reduce4_u_smem(uint32_t& v, uint32_t* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    s256[threadIdx.x] = v; __syncthreads(); __syncthreads();
#endif
}
__device__ __forceinline__ void gr_asym_reduce4_u_pair_smem(uint32_t& a, uint32_t& b, uint32_t* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1); a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1); b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    s512[threadIdx.x] = a; __syncthreads(); __syncthreads();
#endif
}
"""

    seams_cpp = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#endif
#if defined(HERD_IMMA_REPACK_ENGINE)
bool moe_card(Engine* e, int index, int rows) {
    const auto* tp2_eng_mc = gm::sym_tp2_lookup_engine(e);
    bool routed_ok = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_,
                                         tp2_eng_mc ? tp2_eng_mc->rank : -1);
    if (!routed_ok) {
        routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
        if (routed_ok && tp2_eng_mc) {
            (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_, tp2_eng_mc->rank, e->st_);
        }
    }
    return routed_ok;
}
bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {
    const auto* tp2_eng = gm::sym_tp2_lookup_engine(e);
    if (gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_,
                            tp2_eng ? tp2_eng->rank : -1)) {
        return true;
    }
    const bool ok = original_q4_route_card(e, il, rows, ids, weights);
    if (ok && tp2_eng) {
        (void)gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, tp2_eng->rank, e->st_);
    }
    return ok;
}
bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1,
                              const int* seqs, const int32_t* tokens, int m,
                              int32_t* out_guesses, bool allow_graph = true,
                              int step_i = 0, bool save_own = false) {
    if (!e0 || !e1 || m < 1 || m > 4 || step_i < 0 || (step_i > 0 && m != 1)) return false;
    int64_t pos_arr[4] = {};
    for (int k = 0; k < m; ++k) {
        pos_arr[k] = e0->pos_ + step_i;
        if (pos_arr[k] + 1 > e0->opt_.max_context) return false;
        e0->cover(pos_arr[k] + 1);
        h_ptrs0.p[k] = (step_i == 0) ? e0->seq_state(sk, e0->hn_) : (e0->hn_ + e0->draft_h_floats());
    }
    auto make_draft_body = [&]() {
        q4->layer_tail(L, il, m);
        if (save_own && m == 1 && q4->hn_) {
            const size_t dh = size_t(q4->draft_h_floats());
            copy2(q4->r_, q4->hn_ + dh, int(dh), nullptr, nullptr, 0, q4->st_);
        }
        q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
    };
    auto make_dkey = [&](Engine* e) {
        std::vector<int> k;
        k.push_back(0x53544452);
        k.push_back(m);
        k.push_back(dr);
        k.push_back(step_i);
        k.push_back(int(save_own));
        return k;
    };
    for (int k = 0; k < m; ++k) {
        out_guesses[k] = e1->h_picks_[k].token;
        if (step_i == 0) {
            e0->ahead_pos_ = pos_arr[k];
            e0->ahead_tok_ = tokens[k];
        }
    }
    return true;
}
#if defined(STRATA_USE_HIP)
int32_t rocm_sym_tp2_draft(Engine* e, int32_t token, int i, float* prob) {
    if (!gm::sym_tp2_enabled_by_env() || !e || !sym_tp2_can_take_pair(e, 1)) {
        return original_sym_draft(e, token, i, prob);
    }
    if (i < 0 || token < 0 || token >= e->n_vocab_ || e->pos_ + i >= e->opt_.max_context) {
        if (prob) *prob = 0.0f;
        return -1;
    }
    Engine* e1 = e->next_.get();
    int32_t g = -1;
    const bool save_own = (e->opt_.window > i + 2);
    if (!sym_tp2_draft_batch_pair(e, e1, &e->bound_, &token, 1, &g, true, i, save_own)) {
        if (prob) *prob = 0.0f;
        return -1;
    }
    return g;
}
#endif
extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_dense(const void* ptr) noexcept {
#if defined(STRATA_USE_HIP)
    if (!imma_repack_active()) return false;
#endif
    return ptr != nullptr;
}
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(const void* p) noexcept {
#if defined(STRATA_USE_HIP)
    if (!imma_repack_active()) return false;
#endif
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(p)) return false;
#endif
    return p != nullptr;
}
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(const void* p) noexcept {
#if defined(STRATA_USE_HIP)
    if (!imma_repack_active()) return false;
#endif
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(p)) return false;
#endif
    return p != nullptr;
}
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_rN(const void* p) noexcept {
#if defined(STRATA_USE_HIP)
    if (!imma_repack_active()) return false;
#endif
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(p)) return false;
#endif
    return p != nullptr;
}
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(const void* p) noexcept {
#if defined(STRATA_USE_HIP)
    if (!imma_repack_active()) return false;
#endif
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(p)) return false;
    if (g_packed_dparity.active) {}
#endif
    return p != nullptr;
}
#endif
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void*) noexcept {}
#endif
"""

    return {
        "compat": compat,
        "grouped_hpp": grouped_hpp,
        "grouped_hip": grouped_hip,
        "repack": repack_hip,
        "u4": u4_experts_hip,
        "gr_asym": gr_asym_hip,
        "seams": seams_cpp,
    }


def run_all_audits(fx: Dict[str, str]) -> List[str]:
    return (
        audit_r1_compat_header(fx["compat"])
        + audit_r2_route_top8(fx["grouped_hpp"], fx["grouped_hip"])
        + audit_r3_rdna2_kernels(fx["repack"], fx["u4"], fx["gr_asym"])
        + audit_r4_seams(fx["seams"])
    )


# 18 targeted single-fault adversarial mutants:
# (name, target_file_key, mutator_fn, expected_rule_prefix)
ADVERSARIAL_MUTANTS: Tuple[Tuple[str, str, Callable[[str], str], str], ...] = (
    (
        "M01_compat_drop_ds_swizzle",
        "compat",
        lambda s: s.replace("__builtin_amdgcn_ds_swizzle", "__shfl_xor_dummy"),
        "R1_DS_SWIZZLE_MISSING",
    ),
    (
        "M02_compat_wrong_swizzle_mask",
        "compat",
        lambda s: s.replace("| 0x1f", "| 0x00"),
        "R1_DS_SWIZZLE_WRONG_MASK",
    ),
    (
        "M03_compat_drop_global_ptr_as1",
        "compat",
        lambda s: s.replace("T __attribute__((address_space(1)))*", "T*"),
        "R1_GLOBAL_PTR_NO_AS1",
    ),
    (
        "M04_route_hip_has_syncthreads",
        "grouped_hip",
        lambda s: s.replace("float e = (tid < 8)", "__syncthreads();\n    float e = (tid < 8)"),
        "R2_ROUTE_HIP_NONZERO_BARRIERS",
    ),
    (
        "M05_route_parity_before_softmax",
        "grouped_hip",
        lambda s: s.replace(
            "float e = (tid < 8)",
            "if (parity_rank >= 0) my_v = -3.4e38f;\n    float e = (tid < 8)",
        ),
        "R2_ROUTE_PARITY_BEFORE_SOFTMAX",
    ),
    (
        "M06_route_drop_default_parity_arg",
        "grouped_hpp",
        lambda s: s.replace(", int parity_rank = -1", ""),
        "R2_HDR_MISSING_DEFAULT_PARITY",
    ),
    (
        "M07_repack_reintroduce_unroll1",
        "repack",
        lambda s: s.replace("        for (int kt = 0; kt < k128", "#pragma unroll 1\n        for (int kt = 0; kt < k128"),
        "R3_REPACK_",
    ),
    (
        "M08_u4_down_warp_dot_wrong_mask4",
        "u4",
        lambda s: s.replace(
            "a += __shfl_xor_sync(0xffffffffu, a, 16);",
            "a += __shfl_xor_sync(0xffffffffu, a, 4);",
        ),
        "R3_U4_WARP_DOT_WRONG_MASK4",
    ),
    (
        "M09_u4_down_warp_dot_hip_barrier",
        "u4",
        lambda s: s.replace("(void)s_dot; (void)tid;", "__syncthreads(); (void)s_dot; (void)tid;"),
        "R3_U4_WARP_DOT_HIP_BARRIER",
    ),
    (
        "M10_u4_drop_global_ptr_in_down",
        "u4",
        lambda s: s.replace(
            "HERD_GLOBAL_PTR(const uint4) wd_u4 = reinterpret_cast<HERD_GLOBAL_PTR(const uint4)>(d_slots_layer[0]);",
            "const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_slots_layer[0]);",
        ),
        "R3_U4_MISSING_GLOBAL_PTR[imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel]",
    ),
    (
        "M11_gr_asym_reduce4_hip_barrier",
        "gr_asym",
        lambda s: s.replace(
            "v += __shfl_xor_sync(0xffffffffu, v, 2);",
            "v += __shfl_xor_sync(0xffffffffu, v, 2); __syncthreads();",
            1,
        ),
        "R3_GR_ASYM_RED4_BARRIER[gr_asym_reduce4_f_smem]",
    ),
    (
        "M12_seams_gdn_o07_missing_repack_gate",
        "seams",
        lambda s: s.replace(
            "bool herd_imma_gdn_mixed2_conv_gates_r1(const void* p) noexcept {\n#if defined(STRATA_USE_HIP)\n    if (!imma_repack_active()) return false;\n#endif",
            "bool herd_imma_gdn_mixed2_conv_gates_r1(const void* p) noexcept {",
        ),
        "R4_GDN_O07_MISSING_REPACK_GATE[herd_imma_gdn_mixed2_conv_gates_r1]",
    ),
    (
        "M13_seams_gdn_o07_leaks_tp2_lookup",
        "seams",
        lambda s: s.replace(
            "#if defined(__MUSA_BUILD__)\n    if (gm::tp2_lookup_dense(p)) return false;\n#endif",
            "if (gm::tp2_lookup_dense(p)) return false;",
            1,
        ),
        "R4_GDN_O07_LEAKS_TP2_LOOKUP[herd_imma_gdn_mixed2_conv_gates_r1]",
    ),
    (
        "M14_seams_moe_card_redundant_parity_filter",
        "seams",
        lambda s: s.replace(
            "if (!routed_ok) {",
            "if (routed_ok && tp2_eng_mc) gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, 8, 0, e->st_);\n    if (!routed_ok) {",
        ),
        "R4_ROUTE_REDUNDANT_PARITY_FILTER[moe_card]",
    ),
    (
        "M15_seams_draft_rejects_step_gt0",
        "seams",
        lambda s: s.replace("if (i < 0 || token < 0", "if (i != 0 || token < 0"),
        "R4_ROCM_DRAFT_STILL_REJECTS_GT0",
    ),
    (
        "M16_seams_draft_overwrites_ahead_on_step_gt0",
        "seams",
        lambda s: s.replace(
            "if (step_i == 0) {\n            e0->ahead_pos_ = pos_arr[k];",
            "{\n            e0->ahead_pos_ = pos_arr[k];",
        ),
        "R4_DRAFT_OVERWRITES_AHEAD_ON_CHAIN",
    ),
    (
        "M17_seams_draft_missing_save_own_copy2",
        "seams",
        lambda s: s.replace("copy2(q4->r_, q4->hn_ + dh, int(dh), nullptr, nullptr, 0, q4->st_);", ""),
        "R4_DRAFT_BATCH_MISSING_SAVE_OWN",
    ),
    (
        "M18_seams_draft_dkey_missing_step_i",
        "seams",
        lambda s: s.replace("k.push_back(step_i);\n", ""),
        "R4_DRAFT_DKEY_MISSING_STEP_I",
    ),
)


# ---------------------------------------------------------------------------
# Live Test Suite
# ---------------------------------------------------------------------------

class WaveR3CRdna2MtpAdversarialTest(unittest.TestCase):

    def test_r1_compat_static_and_live_hipcc_gfx1030_assembly_oracle(self) -> None:
        """Subset {R1}: herd_rocm_compat.cuh static audit + live gfx1030 AMDGCN ISA proof."""
        errs = audit_r1_compat_header(HDR_COMPAT.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "R1 compat header audit failed:\n  - " + "\n  - ".join(errs))

        if not HIPCC.exists():
            self.skipTest(f"{HIPCC} unavailable for live gfx1030 assembly proof")

        probe_src = r"""
#include "herd_rocm_compat.cuh"
#include <cstdint>

extern "C" __global__ void probe_swizzle_f32(float* out, const float* in) {
    float v = in[threadIdx.x];
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    out[threadIdx.x] = v;
}

extern "C" __global__ void probe_swizzle_u32(uint32_t* out, const uint32_t* in) {
    uint32_t v = in[threadIdx.x];
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    out[threadIdx.x] = v;
}

extern "C" __global__ void probe_swizzle_i32_const_and_fallback(
    int32_t* out, const int32_t* in, int dyn_mask) {
    int32_t a = in[threadIdx.x];
    a += __shfl_xor_sync(0xffffffffu, a, 4);
    a += __shfl_xor_sync(0xffffffffu, a, dyn_mask);
    a += __shfl_xor_sync(0xffffffffu, a, 2, 16);
    out[threadIdx.x] = a;
}

extern "C" __global__ void probe_global_ptr_load(
    uint4* out, const void* const* table, int idx) {
    HERD_GLOBAL_PTR(const uint4) p = (HERD_GLOBAL_PTR(const uint4))(table[idx]);
    out[threadIdx.x] = p[threadIdx.x];
}

void host_touch_global_ptr(const void* raw) {
    HERD_GLOBAL_PTR(const uint4) p = (HERD_GLOBAL_PTR(const uint4))(raw);
    (void)p;
}
"""
        with tempfile.TemporaryDirectory(prefix="wave_r3c_asm_") as td:
            src_p = Path(td) / "probe.hip"
            asm_p = Path(td) / "probe.s"
            obj_p = Path(td) / "probe.o"
            src_p.write_text(probe_src, encoding="utf-8")

            # 1. Host + device compile with -Wall -Wextra -Werror (catches host address_space(1) leakage!)
            p_obj = subprocess.run(
                [
                    str(HIPCC),
                    "--offload-arch=gfx1030",
                    "-std=c++20",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DSTRATA_USE_HIP",
                    "-D__HIP_PLATFORM_AMD__",
                    f"-I{GM_SRC}",
                    "-c",
                    str(src_p),
                    "-o",
                    str(obj_p),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                p_obj.returncode,
                0,
                f"hipcc -Werror host+device probe failed:\n{p_obj.stderr}",
            )

            # 2. Device-only gfx1030 ISA assembly inspection
            p_asm = subprocess.run(
                [
                    str(HIPCC),
                    "--offload-arch=gfx1030",
                    "-std=c++20",
                    "-O3",
                    "--cuda-device-only",
                    "-S",
                    "-DSTRATA_USE_HIP",
                    "-D__HIP_PLATFORM_AMD__",
                    f"-I{GM_SRC}",
                    str(src_p),
                    "-o",
                    str(asm_p),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(p_asm.returncode, 0, f"hipcc -S failed:\n{p_asm.stderr}")
            asm_text = asm_p.read_text(encoding="utf-8")

            def func_asm(sym: str) -> str:
                m = re.search(rf"^{re.escape(sym)}:.*?(?=^\.Lfunc_end\d+:)", asm_text, re.MULTILINE | re.DOTALL)
                self.assertIsNotNone(m, f"Kernel symbol {sym} missing from gfx1030 assembly")
                return m.group(0)

            for sym in ("probe_swizzle_f32", "probe_swizzle_u32"):
                fa = func_asm(sym)
                swiz = re.findall(r"\bds_swizzle_b32\b.*", fa)
                bperm = re.findall(r"\bds_bpermute_b32\b", fa)
                self.assertEqual(
                    len(bperm),
                    0,
                    f"{sym} regressed to ds_bpermute_b32 instead of single-instruction ds_swizzle_b32!\n{fa}",
                )
                self.assertGreaterEqual(
                    len(swiz),
                    5,
                    f"{sym} emitted only {len(swiz)} ds_swizzle_b32 instructions (expected 5 for masks 16/8/4/2/1)\n{fa}",
                )

            fa_mix = func_asm("probe_swizzle_i32_const_and_fallback")
            self.assertIn("ds_swizzle_b32", fa_mix, "const i32 mask=4 did not emit ds_swizzle_b32")
            self.assertIn("ds_bpermute_b32", fa_mix, "dynamic/non-32 fallback did not lower cleanly")

            fa_gp = func_asm("probe_global_ptr_load")
            self.assertIn(
                "global_load_dwordx4",
                fa_gp,
                f"HERD_GLOBAL_PTR failed to emit global_load_dwordx4!\n{fa_gp}",
            )
            self.assertNotIn(
                "flat_load_dwordx4",
                fa_gp,
                f"HERD_GLOBAL_PTR still emitted flat_load_dwordx4 interlock!\n{fa_gp}",
            )

    def test_r2_route_top8_static_and_ieee754_parity_oracle(self) -> None:
        """Subset {R2}: grouped.{hpp,hip} Wave32 zero-barrier + IEEE-754 parity CCT oracle."""
        errs = audit_r2_route_top8(
            HDR_GROUPED.read_text(encoding="utf-8"),
            SRC_GROUPED.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R2 route_top8 static audit failed:\n  - " + "\n  - ".join(errs))

        # Combinatorial IEEE-754 oracle: n_expert x adversarial distributions x parity_rank
        def make_dist(kind: str, n: int) -> List[float]:
            if kind == "normal_spread":
                return [math.sin(i * 1.37 + 0.2) * 5.0 - 0.01 * (i % 7) for i in range(n)]
            if kind == "all_ties_zero":
                return [0.0] * n
            if kind == "neg_zero_vs_pos_zero_ties":
                return [-0.0 if (i % 2 == 0) else 0.0 for i in range(n)]
            if kind == "all_extreme_neg_1e30":
                return [-1e30] * n
            if kind == "all_even_huge_odd_tiny":
                return [10.0 - 0.01 * i if (i % 2 == 0) else -20.0 + 0.001 * i for i in range(n)]
            if kind == "all_odd_huge_even_tiny":
                return [10.0 - 0.01 * i if (i % 2 == 1) else -20.0 + 0.001 * i for i in range(n)]
            if kind == "identical_top12_and_subnormals":
                arr = [1e-40 * (i % 5) for i in range(n)]
                for idx in range(min(n, 12)):
                    arr[n - 1 - idx] = 3.5
                return arr
            raise ValueError(kind)

        dists = (
            "normal_spread",
            "all_ties_zero",
            "neg_zero_vs_pos_zero_ties",
            "all_extreme_neg_1e30",
            "all_even_huge_odd_tiny",
            "all_odd_huge_even_tiny",
            "identical_top12_and_subnormals",
        )
        for n_expert in (8, 128, 256):
            for kind in dists:
                logits = make_dist(kind, n_expert)
                g_ids, g_w = simulate_route_top8_128t_smem(logits, n_expert, -1)
                w32_ids, w32_w = simulate_route_top8_wave32_ds_swizzle(logits, n_expert, -1)
                self.assertEqual(w32_ids, g_ids, f"Wave32 vs 128T ID mismatch on ({n_expert}, {kind})")
                self.assertEqual(
                    [_f32_bits(x) for x in w32_w],
                    [_f32_bits(x) for x in g_w],
                    f"Wave32 vs 128T 0-ULP weight mismatch on ({n_expert}, {kind})",
                )
                self.assertEqual(len(set(g_ids)), 8)
                self.assertTrue(all(0 <= eid < n_expert for eid in g_ids))
                self.assertAlmostEqual(sum(g_w), 1.0, places=5)

                # Deterministic smaller-ID tie-break witness for -0.0f / +0.0f
                if kind in ("all_ties_zero", "neg_zero_vs_pos_zero_ties", "all_extreme_neg_1e30"):
                    self.assertEqual(g_ids, list(range(8)), f"Tie-break failed on ({n_expert}, {kind})")

                # Rank 0 & Rank 1 exact complementarity & 0-ULP global weight preservation
                i0, w0 = simulate_route_top8_wave32_ds_swizzle(logits, n_expert, 0)
                i1, w1 = simulate_route_top8_wave32_ds_swizzle(logits, n_expert, 1)
                r0_ref, rw0_ref = simulate_route_top8_128t_smem(logits, n_expert, 0)
                r1_ref, rw1_ref = simulate_route_top8_128t_smem(logits, n_expert, 1)
                self.assertEqual((i0, w0), (r0_ref, rw0_ref))
                self.assertEqual((i1, w1), (r1_ref, rw1_ref))

                for k in range(8):
                    if (g_ids[k] & 1) == 0:
                        self.assertEqual(i0[k], g_ids[k])
                        self.assertEqual(_f32_bits(w0[k]), _f32_bits(g_w[k]))
                        self.assertEqual(i1[k], -1)
                        self.assertEqual(w1[k], 0.0)
                    else:
                        self.assertEqual(i1[k], g_ids[k])
                        self.assertEqual(_f32_bits(w1[k]), _f32_bits(g_w[k]))
                        self.assertEqual(i0[k], -1)
                        self.assertEqual(w0[k], 0.0)
                self.assertAlmostEqual(sum(w0) + sum(w1), sum(g_w), places=5)

        # Falsification witness: filtering parity BEFORE softmax breaks sum(w0)+sum(w1)==1.0
        bad_logits = make_dist("all_even_huge_odd_tiny", 256)
        _, bw0 = simulate_buggy_parity_before_softmax(bad_logits, 256, 0)
        _, bw1 = simulate_buggy_parity_before_softmax(bad_logits, 256, 1)
        self.assertGreater(abs((sum(bw0) + sum(bw1)) - 1.0), 0.9)

    def test_r3_rdna2_kernels_zero_barrier_and_musa_preservation(self) -> None:
        """Subset {R3}: imma_repack, imma_u4_experts, imma_gr_u4_asym RDNA2 optimizations & MUSA 0-regression."""
        errs = audit_r3_rdna2_kernels(
            SRC_REPACK.read_text(encoding="utf-8"),
            SRC_U4_EXPERTS.read_text(encoding="utf-8"),
            SRC_GR_ASYM.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R3 RDNA2 kernel audit failed:\n  - " + "\n  - ".join(errs))

    def test_r4_seams_gdn_o07_fused_route_and_3step_w4_mtp(self) -> None:
        """Subset {R4}: seams.cpp GDN O-07 unlock, fused parity route, and 3-step w=4 Sym-TP2 MTP."""
        errs = audit_r4_seams(SRC_SEAMS.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "R4 seams audit failed:\n  - " + "\n  - ".join(errs))

    def test_r5_adversarial_18_mutant_kill_matrix(self) -> None:
        """Subset {R5}: 0 FP on canonical golden + 18/18 targeted single-fault mutants killed by exact rule ID."""
        golden = build_golden_fixtures()
        golden_errs = run_all_audits(golden)
        self.assertEqual(
            golden_errs,
            [],
            "Golden fixture produced false positives:\n  - " + "\n  - ".join(golden_errs),
        )

        killed = 0
        for mname, key, mutator, expected_rule in ADVERSARIAL_MUTANTS:
            fx = dict(golden)
            mutated = mutator(fx[key])
            self.assertNotEqual(mutated, fx[key], f"Mutant {mname} was a no-op against golden[{key}]!")
            fx[key] = mutated
            m_errs = run_all_audits(fx)
            self.assertTrue(
                any(e.startswith(expected_rule) for e in m_errs),
                f"Mutant {mname} ESCAPED! Expected rule starting with '{expected_rule}', got: {m_errs}",
            )
            killed += 1
        self.assertEqual(killed, len(ADVERSARIAL_MUTANTS))


if __name__ == "__main__":
    unittest.main()
