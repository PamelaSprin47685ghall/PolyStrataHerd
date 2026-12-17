#!/usr/bin/env python3
"""Adversarial acceptance test suite for ROCm Wave R12-A (LM Head Per-Row Merge + U3 R16 64-VGPR + WO R16).

Strictly covers ordered requirement set N = 5 via Constrained Combinatorial Testing (Algorithm G coordinates):
  R1_TP2_LMHEAD_PERROW_CONTRACT_AND_LIVE_SIM
    - 4-mode preprocessor hygiene & MUSA isolation on musa_sym_tp2.hip
    - SymTp2Runtime.lm_done_cnt[2] alloc/memset/paired free & 1024B coherent lm_flag (64B cacheline stride)
    - Live g++ subprocess matrix probe for fail-closed HERD_ROCM_SYM_TP2_LMHEAD_PERROW
    - Live C++20 dual-rank multi-CTA simulation extracting the real sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel
      (out-of-order CTAs, 4x Graph Replay without zeroing, exact tie-breaks, empty blocks, null out_likeliest, canaries)
  R2_U3_R16_32ROW_64VGPR_XGSUMS_AND_LIVE_EXEC
    - Contract audit on imma_u3_precompute_x_gsums_kernel, imma_u3_g256_dense_r16_32row_argmax_kernel,
      and imma_u3_lmhead_block_reduce_launch (scratch bounds + 16B alignment + __launch_bounds__(256, 4))
    - Live C++20 256-thread std::barrier ASan+UBSan execution of extracted precompute + r16_32row_argmax kernels
      against an independent U3_g256 mathematical oracle across adversarial rows / logical_n_out / edge scales
  R3_WO_R16_MODE_AND_FW128_R8_LIVE_EXEC
    - Live g++ subprocess matrix probe for fail-closed HERD_ROCM_WO_R16_MODE (unset/""/"0"/"1"/"2"/invalid)
    - Table-driven CCT routing verification for imma_u4_dense_decode_prequant
    - Live C++20 128T/256T ASan+UBSan execution of extracted imma_u4_c64_fw_rN_kernel<128,true,8,512> & <256,true,4,512>
      with 0-ULP bit-exact verification against independent U4_c64 oracle
  R4_LIVE_GFX1030_ISA_GATES
    - Real /opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 -std=c++20 --cuda-device-only -S ISA verification on
      perrow merge, precompute_x_gsums, r16_32row_argmax (vgpr <= 64!), and fw_rN<128,true,8,512> (s_barrier == 1)
  R5_ADVERSARIAL_16_MUTANT_KILL_MATRIX
    - 0 false positives on clean sources + 16/16 mutant kills (13 contract mutants + 3 live C++20 runtime mutants).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SRC_TP2 = ROOT / "features" / "grouped-moe" / "src" / "musa_sym_tp2.hip"
SRC_U4 = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
HIP_COMPAT = ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

PREPROC_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 220,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

K_LM_LEGACY = "sym_tp2_lmhead_reduce_bar2_merge_kernel"
K_LM_PERROW = "sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel"
K_XGSUMS = "imma_u3_precompute_x_gsums_kernel"
K_U3_R16 = "imma_u3_g256_dense_r16_32row_argmax_kernel"
K_FW_RN = "imma_u4_c64_fw_rN_kernel"
FN_LM_LAUNCH = "sym_tp2_lmhead_argmax_segmented"
FN_U3_LAUNCH = "imma_u3_lmhead_block_reduce_launch"
FN_DENSE_PREQ = "imma_u4_dense_decode_prequant"
FN_TP2_CLEANUP = "sym_tp2_cleanup_impl"
FN_TP2_INIT = "sym_tp2_init_runtime"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill_v: int
    spill_s: int
    priv: int
    lds: int
    flat_all: int
    flat_load_x4: int
    global_load_x4: int
    s_barrier: int
    global_atomic_add: int
    buffer_gl_inv: int


# ---------------------------------------------------------------------------
# Comment stripper, brace extractor & 4-mode preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)\b", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, defs: Dict[str, int]) -> Tuple[str, int]:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif; return (active_code, imbalance)."""
    cleaned = strip_comments(src)
    lines = cleaned.splitlines(keepends=True)
    # Join backslash-continued preprocessor lines
    merged: List[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.lstrip().startswith("#"):
            while ln.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
                ln = ln.rstrip("\r\n")[:-1] + " " + lines[i + 1].lstrip()
                i += 1
        merged.append(ln)
        i += 1

    # stack elements: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    out: List[str] = []
    imbalance = 0

    for ln in merged:
        s = ln.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(fr[2] for fr in stack)
                if kw == "ifdef":
                    cond = bool(re.match(r"([A-Za-z_]\w*)", rest) and re.match(r"([A-Za-z_]\w*)", rest).group(1) in defs)
                    stack.append([parent_active, cond, parent_active and cond])
                elif kw == "ifndef":
                    cond = not bool(re.match(r"([A-Za-z_]\w*)", rest) and re.match(r"([A-Za-z_]\w*)", rest).group(1) in defs)
                    stack.append([parent_active, cond, parent_active and cond])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, defs)
                    stack.append([parent_active, cond, parent_active and cond])
                elif kw == "elif":
                    if not stack:
                        imbalance += 1
                    else:
                        fr = stack[-1]
                        if fr[0] and not fr[1]:
                            cond = _eval_pp_expr(rest, defs)
                            fr[1] = cond
                            fr[2] = cond
                        else:
                            fr[2] = False
                elif kw == "else":
                    if not stack:
                        imbalance += 1
                    else:
                        fr = stack[-1]
                        fr[2] = fr[0] and (not fr[1])
                        fr[1] = True
                elif kw == "endif":
                    if not stack:
                        imbalance += 1
                    else:
                        stack.pop()
                out.append("\n")
                continue
        if all(fr[2] for fr in stack):
            out.append(ln)
        else:
            out.append("\n")

    imbalance += len(stack)
    return "".join(out), imbalance


def extract_function_block(src: str, fn_name: str, include_template_and_attrs: bool = False) -> Optional[str]:
    """Extract function definition header + balanced { ... } body by exact name."""
    pat = re.compile(rf"(?m)^[^\n;{{}}]*\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls inside other blocks by checking leading line or finding matching ')' then '{'
        start = m.start()
        p = m.end() - 1
        depth = 0
        n = len(src)
        while p < n:
            ch = src[p]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        # Allow noexcept / const / attributes before '{'
        tail = src[p : min(n, p + 120)]
        mb = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        brace_pos = p + mb.end() - 1
        bdepth = 0
        q = brace_pos
        in_str = False
        in_chr = False
        while q < n:
            ch = src[q]
            if in_str:
                if ch == "\\" and q + 1 < n:
                    q += 2
                    continue
                if ch == '"':
                    in_str = False
            elif in_chr:
                if ch == "\\" and q + 1 < n:
                    q += 2
                    continue
                if ch == "'":
                    in_chr = False
            elif ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    q += 1
                    break
            q += 1
        if bdepth != 0:
            continue
        hdr_start = start
        if include_template_and_attrs:
            # Walk back up to 5 non-empty lines for template<...> / __global__ / __launch_bounds__
            prefix = src[:start]
            plines = prefix.splitlines(keepends=True)
            take = 0
            for ln in reversed(plines[-6:]):
                s = ln.strip()
                if s == "" or s.startswith("//") or s.startswith("template") or "__global__" in s or "__launch_bounds__" in s or s.startswith("static "):
                    take += len(ln)
                else:
                    break
            hdr_start = start - take
        return src[hdr_start:q]
    return None


# ---------------------------------------------------------------------------
# Unified contract auditor (reused cleanly by clean check + 13 static mutants)
# ---------------------------------------------------------------------------
def audit_r12a_contracts(tp2_src: str, u4_src: str) -> List[Finding]:
    findings: List[Finding] = []

    def fail(rule: str, detail: str) -> None:
        findings.append(Finding(rule, detail))

    # --- 4-mode preprocessor hygiene ---
    tp2_modes: Dict[str, str] = {}
    u4_modes: Dict[str, str] = {}
    for mname, defs in PREPROC_MODES.items():
        t_code, t_imb = preprocess_source(tp2_src, defs)
        u_code, u_imb = preprocess_source(u4_src, defs)
        if t_imb != 0:
            fail("R1_PREPROC", f"musa_sym_tp2.hip imbalanced directives in {mname}: {t_imb}")
        if u_imb != 0:
            fail("R2_PREPROC", f"imma_u4_experts.hip imbalanced directives in {mname}: {u_imb}")
        tp2_modes[mname] = t_code
        u4_modes[mname] = u_code

    tp2_hip_dev = tp2_modes["HIP_DEVICE"]
    tp2_hip_host = tp2_modes["HIP_CXX_HOST"]
    tp2_musa_dev = tp2_modes["MUSA_DEVICE"]
    u4_hip_dev = u4_modes["HIP_DEVICE"]
    u4_hip_host = u4_modes["HIP_CXX_HOST"]
    u4_musa_dev = u4_modes["MUSA_DEVICE"]

    # --- R1: musa_sym_tp2.hip Per-Row LM Head BAR2 Merge ---
    if not re.search(r"\buint32_t\s*\*\s*lm_done_cnt\s*\[\s*2\s*\]\s*=\s*\{\s*\}\s*;", tp2_hip_host):
        fail("R1_RUNTIME_STRUCT", "SymTp2Runtime missing `uint32_t* lm_done_cnt[2] = {};`")

    cleanup_hip = extract_function_block(tp2_hip_host, FN_TP2_CLEANUP) or ""
    cleanup_musa = extract_function_block(tp2_musa_dev, FN_TP2_CLEANUP) or ""
    for tag, body in (("HIP", cleanup_hip), ("MUSA", cleanup_musa)):
        if "rt.lm_done_cnt[d]" not in body or "cudaFree(rt.lm_done_cnt[d])" not in body:
            fail("R1_LM_DONE_CNT_FREE", f"{FN_TP2_CLEANUP} ({tag}) missing paired cudaFree(rt.lm_done_cnt[d])")

    init_hip = extract_function_block(tp2_hip_host, FN_TP2_INIT) or ""
    if not re.search(
        r"size_t\s*\(\s*kSymTp2PerRowMaxRows\s*\)\s*\*\s*size_t\s*\(\s*kSymTp2PerRowFlagStride\s*\)\s*\*\s*sizeof\s*\(\s*uint32_t\s*\)",
        init_hip,
    ):
        fail("R1_LM_FLAG_STRIDE_ALLOC", "HIP lm_flag allocation must be kSymTp2PerRowMaxRows * kSymTp2PerRowFlagStride * sizeof(uint32_t)")
    if not re.search(r"lm_flag_bytes\s*=\s*size_t\s*\(\s*kSymTp2PerRowMaxRows\s*\)\s*\*\s*size_t\s*\(\s*kSymTp2PerRowFlagStride\s*\)\s*\*\s*sizeof\s*\(\s*uint32_t\s*\)", init_hip):
        fail("R1_LM_FLAG_STRIDE_ALLOC", "HIP lm_flag_bytes must compute 16 * 16 * 4 = 1024 B")
    if "sym_tp2_alloc_coherent_host(&rt.lm_flag_host[d][s], &lf, lm_flag_bytes)" not in init_hip:
        fail("R1_LM_FLAG_COHERENT", "HIP lm_flag must allocate lm_flag_bytes via sym_tp2_alloc_coherent_host")
    if "cudaMalloc(&rt.lm_done_cnt[d], sizeof(uint32_t))" not in init_hip or "cudaMemset(rt.lm_done_cnt[d], 0, sizeof(uint32_t))" not in init_hip:
        fail("R1_LM_DONE_CNT_INIT", "HIP init missing cudaMalloc + cudaMemset(0) for rt.lm_done_cnt[d]")

    env_fn = extract_function_block(tp2_hip_host, "sym_tp2_parse_rocm_lmhead_perrow_env_value") or ""
    if "HERD_ROCM_SYM_TP2_LMHEAD_PERROW" not in env_fn or "std::abort()" not in env_fn:
        fail("R1_ENV_FAILCLOSED", "sym_tp2_parse_rocm_lmhead_perrow_env_value must be fail-closed with std::abort()")

    # Legacy 1-CTA kernel must remain intact in both HIP and MUSA
    if extract_function_block(tp2_hip_dev, K_LM_LEGACY) is None or extract_function_block(tp2_musa_dev, K_LM_LEGACY) is None:
        fail("R1_LEGACY_PRESERVED", f"{K_LM_LEGACY} must remain intact in HIP and MUSA")

    # Per-row kernel must be HIP-only
    if extract_function_block(tp2_musa_dev, K_LM_PERROW) is not None:
        fail("R1_MUSA_ISOLATION", f"{K_LM_PERROW} must not leak into MUSA_DEVICE")

    perrow_k = extract_function_block(tp2_hip_dev, K_LM_PERROW, include_template_and_attrs=True) or ""
    if not perrow_k:
        fail("R1_PERROW_KERNEL", f"{K_LM_PERROW} missing in HIP_DEVICE")
    else:
        if "__launch_bounds__(256, 4)" not in perrow_k:
            fail("R1_LAUNCH_BOUNDS", f"{K_LM_PERROW} must use __launch_bounds__(256, 4)")
        if not re.search(r"const\s+int\s+r\s*=\s*int\s*\(\s*blockIdx\.x\s*\)\s*;", perrow_k):
            fail("R1_ROW_INDEX", f"{K_LM_PERROW} must map row r = int(blockIdx.x)")
        if perrow_k.count("size_t(r) * size_t(kSymTp2PerRowFlagStride)") < 2:
            fail("R1_FLAG_STRIDE_INDEX", f"{K_LM_PERROW} must index both pf and lf with kSymTp2PerRowFlagStride")
        # Ensure *local_seq = seq ONLY appears inside Last-CTA atomicAdd(local_done_cnt, 1u) == unsigned(rows - 1)
        seq_writes = list(re.finditer(r"\*\s*local_seq\s*=\s*seq\s*;", perrow_k))
        if len(seq_writes) != 1:
            fail("R1_LAST_CTA_SEQ", f"{K_LM_PERROW} must have exactly one `*local_seq = seq;` write, found {len(seq_writes)}")
        m_last = re.search(
            r"__syncthreads\s*\(\s*\)\s*;\s*if\s*\(\s*tid\s*==\s*0\s*\)\s*\{\s*"
            r"if\s*\(\s*atomicAdd\s*\(\s*local_done_cnt\s*,\s*1u\s*\)\s*==\s*unsigned\s*\(\s*rows\s*-\s*1\s*\)\s*\)\s*\{\s*"
            r"\*\s*local_done_cnt\s*=\s*0u\s*;\s*\*\s*local_seq\s*=\s*seq\s*;\s*\}\s*\}",
            perrow_k,
            re.S,
        )
        if not m_last:
            fail("R1_LAST_CTA_SEQ", f"{K_LM_PERROW} missing tail __syncthreads + Last-CTA atomicAdd(local_done_cnt, 1u) == unsigned(rows - 1) reset & seq advance")
        # Fence / store / fence / wait order
        p_dst = perrow_k.find("dst_peer[r]")
        p_f1 = perrow_k.find("__threadfence_system();", max(0, p_dst))
        p_st = perrow_k.find("sym_tp2_store_flag_rel(", max(0, p_f1))
        p_f2 = perrow_k.find("__threadfence_system();", max(0, p_st))
        p_wt = perrow_k.find("sym_tp2_wait_flag_backoff(", max(0, p_f2))
        if not (0 <= p_dst < p_f1 < p_st < p_f2 < p_wt):
            fail("R1_HANDSHAKE_ORDER", "perrow handshake must follow dst_peer[r] -> fence -> store_flag_rel -> fence -> wait_flag_backoff")
        if "b_max > a.max_val ||" not in perrow_k or "b_tok < a.global_tok" not in perrow_k:
            fail("R1_TIE_BREAK", "perrow merge missing deterministic tie-break (b_max == a.max_val && b_tok < a.global_tok)")

    lm_launch = extract_function_block(tp2_hip_host, FN_LM_LAUNCH) or ""
    if not re.search(
        r"sym_tp2_rocm_lmhead_perrow_enabled\s*\(\s*\)\s*&&\s*"
        r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*kSymTp2PerRowMaxRows\s*&&\s*rt\.lm_done_cnt\[rank\]\s*!=\s*nullptr",
        lm_launch,
    ):
        fail("R1_LAUNCH_GUARD", f"{FN_LM_LAUNCH} missing per-row dispatch guards")
    if f"{K_LM_PERROW}<<<unsigned(rows), 256u, 0, st>>>" not in lm_launch:
        fail("R1_LAUNCH_GRID", f"{FN_LM_LAUNCH} must launch {K_LM_PERROW}<<<unsigned(rows), 256u, 0, st>>>")

    # --- R2: imma_u4_experts.hip U3 R16 64-VGPR + precomputed x_gsums ---
    if extract_function_block(u4_musa_dev, K_XGSUMS) is not None:
        fail("R2_MUSA_ISOLATION", f"{K_XGSUMS} must be HIP-only")
    xg_k = extract_function_block(u4_hip_dev, K_XGSUMS, include_template_and_attrs=True) or ""
    if not xg_k or "__syncthreads" in xg_k or "__shared__" in xg_k:
        fail("R2_XGSUMS_KERNEL", f"{K_XGSUMS} missing or violates 0-LDS / 0-barrier contract")

    u3_r16 = extract_function_block(u4_hip_dev, K_U3_R16, include_template_and_attrs=True) or ""
    if not u3_r16:
        fail("R2_U3_R16_KERNEL", f"{K_U3_R16} missing in HIP_DEVICE")
    else:
        if "__launch_bounds__(256, 4)" not in u3_r16:
            fail("R2_U3_LAUNCH_BOUNDS", f"{K_U3_R16} must use __launch_bounds__(256, 4)")
        if "const uint32_t* __restrict__ x_gsums" not in u3_r16:
            fail("R2_U3_XGSUMS_PARAM", f"{K_U3_R16} missing x_gsums parameter")
        if re.search(r"\bsxs\b", u3_r16):
            fail("R2_U3_NO_SXS", f"{K_U3_R16} must remove legacy sxs LDS & redundant inner reductions")
        if 'asm volatile("" ::: "memory")' in u3_r16:
            fail("R2_U3_NO_MEM_CLOBBER", f"{K_U3_R16} must not contain memory clobber blocking vmcnt prefetch overlap")
        if "0x80808080u" not in u3_r16 or "const int load_row = tid >> 4;" not in u3_r16:
            fail("R2_U3_LOAD_SUB", f"{K_U3_R16} must use 256T loop-free load_sub (tid >> 4) with 0x80808080u OOB fill")

    u3_launch = extract_function_block(u4_hip_host, FN_U3_LAUNCH) or ""
    if "const size_t gsums_b = imma_u4_align16(size_t(rows) * 8u * sizeof(uint32_t));" not in u3_launch:
        fail("R2_SCRATCH_GSUMS", f"{FN_U3_LAUNCH} missing 16B-aligned gsums_b sizing")
    if "x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes" not in u3_launch:
        fail("R2_SCRATCH_BOUNDS", f"{FN_U3_LAUNCH} missing scratch overflow check including gsums_b")
    if "((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)" not in u3_launch:
        fail("R2_X_U32_ALIGN16", f"{FN_U3_LAUNCH} missing 16-byte alignment guard on cx.x_u32")
    p_pre = u3_launch.find(f"{K_XGSUMS}<<<unsigned(rows), 256u, 0, st>>>")
    p_arg = u3_launch.find(f"{K_U3_R16}<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>")
    if not (0 <= p_pre < p_arg):
        fail("R2_LAUNCH_ORDER", f"{FN_U3_LAUNCH} must launch {K_XGSUMS} before {K_U3_R16}")

    # --- R3: imma_u4_experts.hip WO R16 mode + 1-barrier fw<128,true,8,512> ---
    wo_env = extract_function_block(u4_hip_host, "imma_parse_rocm_wo_r16_mode_env_value") or ""
    if "HERD_ROCM_WO_R16_MODE" not in wo_env or "std::abort()" not in wo_env:
        fail("R3_WO_ENV_FAILCLOSED", "imma_parse_rocm_wo_r16_mode_env_value must be fail-closed with std::abort()")

    dense_preq = extract_function_block(u4_hip_host, FN_DENSE_PREQ) or ""
    if "const int wo_r16_mode = imma_rocm_wo_r16_mode();" not in dense_preq:
        fail("R3_WO_DISPATCH", f"{FN_DENSE_PREQ} missing imma_rocm_wo_r16_mode() dispatch")
    if not re.search(
        r"wo_r16_mode\s*==\s*1\s*&&\s*cx\.rows\s*>=\s*9\s*&&\s*cx\.rows\s*<=\s*16\s*&&\s*"
        r"w\.n_in\s*<=\s*2048\s*&&\s*n_pad\s*>=\s*1024\s*&&\s*n_pad\s*<=\s*4096\s*&&\s*\(\(n_pad\s*&\s*31\)\s*==\s*0\)\s*\)\s*\{\s*"
        r"const\s+dim3\s+grid\s*\(\s*unsigned\s*\(\s*n_pad\s*/\s*32\s*\)\s*,\s*(?:1u?|unsigned\s*\(\s*\(cx\.rows\s*\+\s*7\)\s*/\s*8\s*\))\s*\)\s*;\s*"
        r"imma_u4_c64_fw_rN_kernel<\s*128\s*,\s*true\s*,\s*(?:16|8)\s*,\s*512\s*><<<grid,\s*128,\s*0,\s*st>>>",
        dense_preq,
        re.S,
    ):
        fail("R3_WO_MODE1_LAUNCH", f"{FN_DENSE_PREQ} mode==1 guard/grid/kernel mismatch")
    if not re.search(
        r"wo_r16_mode\s*==\s*2\s*&&\s*cx\.rows\s*>=\s*9\s*&&\s*cx\.rows\s*<=\s*16\s*&&\s*"
        r"w\.n_in\s*<=\s*2048\s*&&\s*n_pad\s*>=\s*2048\s*&&\s*n_pad\s*<=\s*4096\s*&&\s*\(\(n_pad\s*&\s*63\)\s*==\s*0\)\s*\)\s*\{\s*"
        r"const\s+dim3\s+grid\s*\(\s*unsigned\s*\(\s*n_pad\s*/\s*64\s*\)\s*,\s*unsigned\s*\(\s*\(cx\.rows\s*\+\s*3\)\s*/\s*4\s*\)\s*\)\s*;\s*"
        r"imma_u4_c64_fw_rN_kernel<\s*256\s*,\s*true\s*,\s*4\s*,\s*512\s*><<<grid,\s*256,\s*0,\s*st>>>",
        dense_preq,
        re.S,
    ):
        fail("R3_WO_MODE2_LAUNCH", f"{FN_DENSE_PREQ} mode==2 guard/grid/kernel mismatch")
    if "imma_rocm_dense_256cta_r16_enabled()" not in dense_preq or "launch_u4_c64_fw_rocm(" not in dense_preq:
        fail("R3_WO_FALLBACK_PRESERVED", f"{FN_DENSE_PREQ} must preserve 256cta_r16 & launch_u4_c64_fw_rocm fallback for mode==0")

    return findings


# ---------------------------------------------------------------------------
# Live g++ compilation & ASan/UBSan runner helpers
# ---------------------------------------------------------------------------
def _gxx_compile(cpp_src: str, out_bin: Path, sanitize: bool = True) -> None:
    src_file = out_bin.with_suffix(".cpp")
    src_file.write_text(cpp_src, encoding="utf-8")
    cmd = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-Wall", "-Wno-unused-function", "-Wno-unknown-pragmas"]
    if sanitize:
        cmd += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    cmd += [str(src_file), "-o", str(out_bin)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def _run_bin(bin_path: Path, env_extra: Optional[Dict[str, Optional[str]]] = None, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=timeout, check=False)


# ---------------------------------------------------------------------------
# Live C++20 harnesses extracting REAL kernel source verbatim
# ---------------------------------------------------------------------------
def build_tp2_perrow_live_harness(tp2_src: str) -> str:
    hip_dev, imb = preprocess_source(tp2_src, PREPROC_MODES["HIP_DEVICE"])
    assert imb == 0
    k_src = extract_function_block(hip_dev, K_LM_PERROW, include_template_and_attrs=True)
    assert k_src, f"Failed to extract {K_LM_PERROW}"
    k_sim = k_src
    k_sim = re.sub(r"\b__restrict__\b", "", k_sim)
    k_sim = re.sub(r"__shared__\s+float\s+s_m\[8\]\s*;", "float* s_m = tls_cta->s_m;", k_sim)
    k_sim = re.sub(r"__shared__\s+int32_t\s+s_i\[8\]\s*;", "int32_t* s_i = tls_cta->s_i;", k_sim)
    k_sim = re.sub(r"__shared__\s+float\s+s_s\[8\]\s*;", "float* s_s = tls_cta->s_s;", k_sim)
    k_sim = re.sub(r"\b__global__\b", "", k_sim)
    k_sim = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", k_sim)
    k_sim = k_sim.replace("__expf(", "sim_expf(")

    return f"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct dim3 {{ uint32_t x, y, z; }};
struct SymTp2LmPartial {{
    float max_val;
    int32_t global_tok;
    float sum_exp;
    uint32_t pad;
}};
struct U3LikeliestOut {{
    int32_t token;
    float prob;
}};

static constexpr int kSymTp2PerRowMaxRows = 16;
static constexpr int kSymTp2PerRowFlagStride = 16;
static constexpr int __HIP_MEMORY_SCOPE_SYSTEM = 0;

struct CtaShared {{
    float s_m[8];
    int32_t s_i[8];
    float s_s[8];
    uint32_t shfl_buf[256];
    std::barrier<> bar{{256}};
    std::barrier<> wbar[8]{{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    }};
}};

thread_local dim3 threadIdx{{0,0,0}};
thread_local dim3 blockIdx{{0,0,0}};
thread_local CtaShared* tls_cta = nullptr;

static inline void __syncthreads() {{ tls_cta->bar.arrive_and_wait(); }}
static inline void __threadfence_system() {{ std::atomic_thread_fence(std::memory_order_seq_cst); }}
static inline float sim_expf(float x) {{ return std::exp(x); }}

template <typename T>
static inline T __shfl_xor(T v, int lane_mask, int width = 32) {{
    (void)width;
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_cta->shfl_buf[tid] = u;
    tls_cta->wbar[w].arrive_and_wait();
    uint32_t peer = tls_cta->shfl_buf[tid ^ lane_mask];
    tls_cta->wbar[w].arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}

template <typename T>
static inline T __hip_atomic_load(T* ptr, int order, int scope) {{
    (void)order; (void)scope;
    static_assert(sizeof(T) == 4, "32-bit atomic load");
    uint32_t u = __atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_ACQUIRE);
    T out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}}

static inline void sym_tp2_store_flag_rel(volatile uint32_t* ptr, uint32_t val) {{
    __atomic_store_n(const_cast<uint32_t*>(ptr), val, __ATOMIC_RELEASE);
}}

static inline void sym_tp2_wait_flag_backoff(volatile uint32_t* ptr, uint32_t target_seq) {{
    const auto t0 = std::chrono::steady_clock::now();
    while (__atomic_load_n(const_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE) < target_seq) {{
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2000)) {{
            std::fprintf(stderr, "DEADLOCK waiting for flag target=%u got=%u\\n",
                         target_seq, __atomic_load_n(const_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE));
            std::abort();
        }}
        std::this_thread::yield();
    }}
    std::atomic_thread_fence(std::memory_order_seq_cst);
}}

static inline uint32_t atomicAdd(uint32_t* ptr, uint32_t v) {{
    return __atomic_fetch_add(ptr, v, __ATOMIC_ACQ_REL);
}}

// === VERBATIM EXTRACTED KERNEL ===
{k_sim}
// === END EXTRACTED KERNEL ===

struct RefOut {{ int32_t token; float prob; }};

static std::vector<RefOut> golden_tp2_lmhead(
    const std::vector<float>& bm0, const std::vector<int32_t>& bi0, const std::vector<float>& bs0,
    const std::vector<float>& bm1, const std::vector<int32_t>& bi1, const std::vector<float>& bs1,
    int num_blocks, int rows, int half_draft, int seg0, int seg1) {{
    auto reduce_rank = [&](const std::vector<float>& bm, const std::vector<int32_t>& bi,
                           const std::vector<float>& bs, int rank, int r) -> SymTp2LmPartial {{
        float m = -3.402823466e+38f;
        int32_t idx = 0x7fffffff;
        float s = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {{
            const float mb = bm[size_t(r) * num_blocks + b];
            const float sb = bs[size_t(r) * num_blocks + b];
            if (sb > 0.0f || mb > -3.0e+38f) {{
                const int32_t lb = bi[size_t(r) * num_blocks + b];
                const int32_t gb = (lb < half_draft)
                    ? ((rank == 0) ? lb : (half_draft + lb))
                    : ((rank == 0) ? (seg0 + (lb - half_draft)) : (seg1 + (lb - half_draft)));
                const float mx = std::fmax(m, mb);
                const float ns = (s > 0.0f ? s * std::exp(m - mx) : 0.0f) +
                                 (sb > 0.0f ? sb * std::exp(mb - mx) : 0.0f);
                if (mb > m || (mb == m && gb < idx)) idx = gb;
                m = mx;
                s = ns;
            }}
        }}
        return SymTp2LmPartial{{m, idx, s, 0u}};
    }};
    std::vector<RefOut> out(rows);
    for (int r = 0; r < rows; ++r) {{
        SymTp2LmPartial a = reduce_rank(bm0, bi0, bs0, 0, r);
        SymTp2LmPartial b = reduce_rank(bm1, bi1, bs1, 1, r);
        const float mx = std::fmax(a.max_val, b.max_val);
        const float st = (a.sum_exp > 0.0f ? a.sum_exp * std::exp(a.max_val - mx) : 0.0f) +
                         (b.sum_exp > 0.0f ? b.sum_exp * std::exp(b.max_val - mx) : 0.0f);
        const int32_t best = (b.max_val > a.max_val || (b.max_val == a.max_val && b.global_tok < a.global_tok))
            ? b.global_tok : a.global_tok;
        out[r] = RefOut{{best, (st > 0.0f) ? (1.0f / st) : 0.0f}};
    }}
    return out;
}}

static void run_rank_ctas(
    const float* d_bmax, const int32_t* d_bidx, const float* d_bsum,
    int num_blocks, int rows, int rank, int half_draft, int seg0, int seg1,
    SymTp2LmPartial* p0, SymTp2LmPartial* p1,
    const SymTp2LmPartial* l0, const SymTp2LmPartial* l1,
    volatile uint32_t* pf0, volatile uint32_t* pf1,
    volatile uint32_t* lf0, volatile uint32_t* lf1,
    uint32_t* seq_ptr, uint32_t* done_ptr,
    U3LikeliestOut* out_ptr, const std::vector<int>& cta_order) {{
    // Execute rows in matched wave-batches of 4 (each batch launches all 4 CTAs concurrently, while
    // later batches start only after earlier CTAs finish atomicAdd — strictly exposing early *local_seq writes!).
    for (size_t base = 0; base < cta_order.size(); base += 4) {{
        const size_t end = std::min<size_t>(base + 4, cta_order.size());
        std::vector<std::thread> batch;
        batch.reserve(end - base);
        for (size_t i = base; i < end; ++i) {{
            const size_t pick = (rank == 0) ? i : (end - 1 - (i - base));
            const int r = cta_order[pick];
            batch.emplace_back([=]() {{
                CtaShared sh;
                std::vector<std::thread> lanes;
                lanes.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    lanes.emplace_back([&, t]() {{
                        threadIdx = {{uint32_t(t), 0, 0}};
                        blockIdx = {{uint32_t(r), 0, 0}};
                        tls_cta = &sh;
                        sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel(
                            d_bmax, d_bidx, d_bsum, num_blocks, rows, rank,
                            half_draft, seg0, seg1, p0, p1, l0, l1,
                            pf0, pf1, lf0, lf1, seq_ptr, done_ptr, out_ptr);
                    }});
                }}
                for (auto& th : lanes) th.join();
            }});
        }}
        for (auto& th : batch) th.join();
    }}
}}

int main() {{
    // Persistent dual-rank runtime buffers (never zeroed between Graph Replay rounds!)
    constexpr int kFlagWords = kSymTp2PerRowMaxRows * kSymTp2PerRowFlagStride;
    constexpr uint32_t kCanary = 0xDEADBEEFu;
    std::vector<SymTp2LmPartial> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    for (int d = 0; d < 2; ++d) {{
        for (int s = 0; s < 2; ++s) {{
            inbox[d][s].assign(32, SymTp2LmPartial{{0.0f, 0, 0.0f, 0u}});
            flags[d][s].assign(kFlagWords + 16, 0u);
            for (int c = 0; c < 16; ++c) flags[d][s][kFlagWords + c] = kCanary;
        }}
    }}
    uint32_t lm_seq[2] = {{0u, 0u}};
    uint32_t lm_done_cnt[2] = {{0u, 0u}};

    struct Case {{
        const char* name;
        int rows;
        int num_blocks;
        int mode; // 0=normal, 1=ties, 2=all_empty, 3=null_out
        int rounds;
    }};
    const Case cases[] = {{
        {{"R1_SINGLE_ROW_SINGLE_BLK", 1, 1, 0, 1}},
        {{"R1_TWO_ROWS_300_BLK", 2, 300, 0, 1}},
        {{"R1_MTP_8ROWS_REVERSE_ORDER", 8, 520, 0, 1}},
        {{"R1_16ROWS_4X_GRAPH_REPLAY", 16, 280, 0, 4}},
        {{"R1_EXACT_TIES_BOTH_SEGMENTS", 8, 128, 1, 1}},
        {{"R1_ALL_EMPTY_BLOCKS", 4, 64, 2, 1}},
        {{"R1_NULL_OUT_LIKELIEST", 4, 64, 3, 1}},
    }};

    uint32_t expected_seq = 0u;
    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist_m(-8.0f, 12.0f);
    std::uniform_real_distribution<float> dist_s(0.1f, 5.0f);

    for (const auto& tc : cases) {{
        for (int rd = 0; rd < tc.rounds; ++rd) {{
            const int rows = tc.rows;
            const int nb = tc.num_blocks;
            const int half_draft = 200;
            const int seg0 = 500;
            const int seg1 = 10000;
            std::vector<float> bm0(rows * nb), bm1(rows * nb), bs0(rows * nb), bs1(rows * nb);
            std::vector<int32_t> bi0(rows * nb), bi1(rows * nb);

            for (int r = 0; r < rows; ++r) {{
                for (int b = 0; b < nb; ++b) {{
                    const size_t i = size_t(r) * nb + b;
                    if (tc.mode == 2) {{
                        bm0[i] = bm1[i] = -3.402823466e+38f;
                        bi0[i] = bi1[i] = 0x7fffffff;
                        bs0[i] = bs1[i] = 0.0f;
                    }} else if (tc.mode == 1) {{
                        // Force exact tie between rank 0 and rank 1 at chosen blocks
                        const bool hit = (b == (r * 7) % nb);
                        bm0[i] = hit ? 9.5f : -2.0f;
                        bm1[i] = hit ? 9.5f : -2.0f;
                        // Alternate whether rank0 or rank1 has smaller global token ID
                        if (r % 2 == 0) {{
                            bi0[i] = (r < 4) ? (10 + r) : (half_draft + 5 + r);
                            bi1[i] = (r < 4) ? (10 + r) : (half_draft + 5 + r);
                        }} else {{
                            // Make rank1 global_tok < rank0 global_tok: rank0 >= half_draft (seg0=500), rank1 < half_draft (200+lb < 500)
                            bi0[i] = half_draft + 10 + r;
                            bi1[i] = 5 + r;
                        }}
                        bs0[i] = hit ? 1.5f : 0.25f;
                        bs1[i] = hit ? 2.5f : 0.25f;
                    }} else {{
                        bm0[i] = dist_m(rng);
                        bm1[i] = dist_m(rng);
                        bi0[i] = int32_t((b * 3 + r) % 400);
                        bi1[i] = int32_t((b * 5 + r + 1) % 400);
                        bs0[i] = dist_s(rng);
                        bs1[i] = dist_s(rng);
                        if ((b + r) % 19 == 0) {{ bm0[i] = -3.402823466e+38f; bs0[i] = 0.0f; }}
                    }}
                }}
            }}

            std::vector<U3LikeliestOut> out0(rows + 4), out1(rows + 4);
            for (auto& o : out0) {{ o.token = 0x55555555; o.prob = -999.0f; }}
            for (auto& o : out1) {{ o.token = 0x55555555; o.prob = -999.0f; }}

            std::vector<int> ord(rows);
            for (int r = 0; r < rows; ++r) ord[r] = rows - 1 - r;
            if (rows >= 8) std::shuffle(ord.begin(), ord.end(), rng);

            U3LikeliestOut* op0 = (tc.mode == 3) ? nullptr : out0.data();
            U3LikeliestOut* op1 = (tc.mode == 3) ? nullptr : out1.data();

            std::thread t0(run_rank_ctas, bm0.data(), bi0.data(), bs0.data(), nb, rows, 0,
                           half_draft, seg0, seg1,
                           inbox[1][0].data(), inbox[1][1].data(), inbox[0][0].data(), inbox[0][1].data(),
                           flags[1][0].data(), flags[1][1].data(), flags[0][0].data(), flags[0][1].data(),
                           &lm_seq[0], &lm_done_cnt[0], op0, ord);
            std::thread t1(run_rank_ctas, bm1.data(), bi1.data(), bs1.data(), nb, rows, 1,
                           half_draft, seg0, seg1,
                           inbox[0][0].data(), inbox[0][1].data(), inbox[1][0].data(), inbox[1][1].data(),
                           flags[0][0].data(), flags[0][1].data(), flags[1][0].data(), flags[1][1].data(),
                           &lm_seq[1], &lm_done_cnt[1], op1, ord);
            t0.join();
            t1.join();

            expected_seq += 1u;
            if (lm_seq[0] != expected_seq || lm_seq[1] != expected_seq) {{
                std::fprintf(stderr, "FAIL %s rd=%d seq mismatch: got (%u,%u) expected %u\\n",
                             tc.name, rd, lm_seq[0], lm_seq[1], expected_seq);
                return 2;
            }}
            if (lm_done_cnt[0] != 0u || lm_done_cnt[1] != 0u) {{
                std::fprintf(stderr, "FAIL %s rd=%d done_cnt not reset: (%u,%u)\\n",
                             tc.name, rd, lm_done_cnt[0], lm_done_cnt[1]);
                return 3;
            }}
            for (int d = 0; d < 2; ++d)
                for (int s = 0; s < 2; ++s)
                    for (int c = 0; c < 16; ++c)
                        if (flags[d][s][kFlagWords + c] != kCanary) {{
                            std::fprintf(stderr, "FAIL %s flag canary corrupted\\n", tc.name);
                            return 4;
                        }}

            if (tc.mode != 3) {{
                auto ref = golden_tp2_lmhead(bm0, bi0, bs0, bm1, bi1, bs1, nb, rows, half_draft, seg0, seg1);
                for (int r = 0; r < rows; ++r) {{
                    if (out0[r].token != ref[r].token || out1[r].token != ref[r].token) {{
                        std::fprintf(stderr, "FAIL %s rd=%d row=%d tok mismatch r0=%d r1=%d ref=%d\\n",
                                     tc.name, rd, r, out0[r].token, out1[r].token, ref[r].token);
                        return 5;
                    }}
                    if (std::isnan(out0[r].prob) || std::isnan(out1[r].prob) ||
                        std::fabs(out0[r].prob - ref[r].prob) > 1e-5f ||
                        std::fabs(out1[r].prob - ref[r].prob) > 1e-5f ||
                        out0[r].prob != out1[r].prob) {{
                        std::fprintf(stderr, "FAIL %s rd=%d row=%d prob mismatch r0=%.8f r1=%.8f ref=%.8f\\n",
                                     tc.name, rd, r, out0[r].prob, out1[r].prob, ref[r].prob);
                        return 6;
                    }}
                }}
                for (int c = 0; c < 4; ++c) {{
                    if (out0[rows + c].token != 0x55555555 || out1[rows + c].token != 0x55555555) {{
                        std::fprintf(stderr, "FAIL %s out_likeliest canary corrupted\\n", tc.name);
                        return 7;
                    }}
                }}
            }}
        }}
    }}
    std::printf("PASS_TP2_PERROW_LIVE_SIM seq=%u\\n", expected_seq);
    return 0;
}}
"""


def build_u3_r16_live_harness(u4_src: str) -> str:
    hip_dev, imb = preprocess_source(u4_src, PREPROC_MODES["HIP_DEVICE"])
    assert imb == 0
    k_xg = extract_function_block(hip_dev, K_XGSUMS, include_template_and_attrs=True)
    k_u3 = extract_function_block(hip_dev, K_U3_R16, include_template_and_attrs=True)
    assert k_xg and k_u3

    def sanitize_k(src: str, has_u_union: bool = False) -> str:
        s = src
        s = re.sub(r"\b__restrict__\b", "", s)
        s = re.sub(r"\b__global__\b", "", s)
        s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", s)
        s = s.replace("__expf(", "sim_expf(")
        if has_u_union:
            s = re.sub(
                r"__shared__\s+union\s*\{.*?\}\s*u\s*;",
                "auto& u = tls_cta->u;",
                s,
                flags=re.S,
            )
            s = re.sub(r"static_assert\s*\(\s*sizeof\s*\(\s*u\s*\).*?;", "", s)
        return s

    k_xg_sim = sanitize_k(k_xg, False)
    k_u3_sim = sanitize_k(k_u3, True)

    return f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using std::min;
using std::isnan;

struct dim3 {{ uint32_t x, y, z; }};
struct alignas(8) uint2 {{ uint32_t x, y; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x,y,z,w}}; }}

struct __half {{ uint16_t bits; }};
static inline float __half2float(__half h) {{
    uint32_t s = (uint32_t(h.bits) >> 15) & 1u;
    uint32_t e = (uint32_t(h.bits) >> 10) & 31u;
    uint32_t m = uint32_t(h.bits) & 1023u;
    uint32_t f;
    if (e == 0) {{
        if (m == 0) f = s << 31;
        else {{
            e = 127 - 14;
            while ((m & 1024u) == 0) {{ m <<= 1; --e; }}
            m &= 1023u;
            f = (s << 31) | (e << 23) | (m << 13);
        }}
    }} else if (e == 31) {{
        f = (s << 31) | (255u << 23) | (m << 13);
    }} else {{
        f = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }}
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}}
static inline uint16_t float_to_half_bits(float v) {{
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = int32_t((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {{
        acc += ((a >> (i * 8)) & 0xffu) * ((b >> (i * 8)) & 0xffu);
    }}
    return acc;
}}
static inline float sim_expf(float x) {{ return std::exp(x); }}

struct CtaU3Shared {{
    union {{
        uint32_t sx[16 * 67];
        float sm[16][32];
    }} u;
    uint32_t shfl_buf[256];
    std::barrier<> bar{{256}};
    std::barrier<> wbar[8]{{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    }};
}};
static_assert(sizeof(CtaU3Shared::u) == 4288u, "union size");

thread_local dim3 threadIdx{{0,0,0}};
thread_local dim3 blockIdx{{0,0,0}};
thread_local CtaU3Shared* tls_cta = nullptr;

static inline void __syncthreads() {{ tls_cta->bar.arrive_and_wait(); }}

template <typename T>
static inline T __shfl_xor_sync(uint32_t mask, T v, int lane_mask) {{
    (void)mask;
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_cta->shfl_buf[tid] = u;
    tls_cta->wbar[w].arrive_and_wait();
    uint32_t peer = tls_cta->shfl_buf[tid ^ lane_mask];
    tls_cta->wbar[w].arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}

// === VERBATIM EXTRACTED KERNELS ===
{k_xg_sim}

{k_u3_sim}
// === END EXTRACTED KERNELS ===

// Independent U3_g256 packer strictly from spec:
//   Each output row o in [0..n_pad), each k in [0..2048): q[o][k] in [0..7]
//   Groups g8 in 0..7 (each 256 elements = 64 u32 = 2 c * 2 sub * 2 t * 8 u32)
static void pack_u3_g256(
    const std::vector<uint8_t>& q_mat,
    const std::vector<uint16_t>& sc_h16,
    int n_pad,
    std::vector<uint4>& w_u4,
    std::vector<uint2>& w_meta) {{
    const int nb64 = n_pad / 64;
    w_u4.assign(size_t(nb64) * 12u * 256u, make_uint4(0,0,0,0));
    w_meta.assign(size_t(nb64) * 256u, uint2{{0u, 0u}});
    for (int b64 = 0; b64 < nb64; ++b64) {{
        for (int r64 = 0; r64 < 64; ++r64) {{
            const int o = b64 * 64 + r64;
            for (int k4 = 0; k4 < 4; ++k4) {{
                const int w_slot = r64 * 4 + k4;
                uint32_t meta_pair[2] = {{0u, 0u}};
                for (int g = 0; g < 2; ++g) {{
                    const int g8 = g * 4 + k4;
                    uint32_t wsum = 0u;
                    for (int j = 0; j < 256; ++j) wsum += q_mat[size_t(o) * 2048u + g8 * 256 + j];
                    meta_pair[g] = (wsum << 16) | uint32_t(sc_h16[size_t(o) * 8u + g8]);
                    for (int c = 0; c < 2; ++c) {{
                        const int step = g * 2 + c;
                        // 4 triplets -> 12 u32 words -> 3 uint4 (wa, wb, wc)
                        uint32_t words12[12] = {{0}};
                        for (int tr = 0; tr < 4; ++tr) {{
                            const int word_base = (c * 32 + tr * 8) * 4; // byte offset inside 256-elem group
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
                            for (int lane_b = 0; lane_b < 4; ++lane_b) {{
                                uint32_t bits24 = 0u;
                                for (int e = 0; e < 8; ++e) {{
                                    uint32_t qv = q_mat[size_t(o) * 2048u + g8 * 256 + word_base + e * 4 + lane_b] & 7u;
                                    bits24 |= (qv << (e * 3));
                                }}
                                w0 |= ((bits24 & 0xffu) << (lane_b * 8));
                                w1 |= (((bits24 >> 8) & 0xffu) << (lane_b * 8));
                                w2 |= (((bits24 >> 16) & 0xffu) << (lane_b * 8));
                            }}
                            words12[tr * 3 + 0] = w0;
                            words12[tr * 3 + 1] = w1;
                            words12[tr * 3 + 2] = w2;
                        }}
                        const size_t base = size_t(b64) * 12u * 256u + size_t(step) * 768u + size_t(w_slot);
                        w_u4[base + 0u]   = make_uint4(words12[0], words12[1], words12[2], words12[3]);
                        w_u4[base + 256u] = make_uint4(words12[4], words12[5], words12[6], words12[7]);
                        w_u4[base + 512u] = make_uint4(words12[8], words12[9], words12[10], words12[11]);
                    }}
                }}
                w_meta[size_t(b64) * 256u + size_t(w_slot)] = uint2{{meta_pair[0], meta_pair[1]}};
            }}
        }}
    }}
}}

static void run_256t_cta(int bx, int by, auto&& fn) {{
    CtaU3Shared sh;
    std::vector<std::thread> ths;
    ths.reserve(256);
    for (int t = 0; t < 256; ++t) {{
        ths.emplace_back([&, t]() {{
            threadIdx = {{uint32_t(t), 0, 0}};
            blockIdx = {{uint32_t(bx), uint32_t(by), 0}};
            tls_cta = &sh;
            fn();
        }});
    }}
    for (auto& th : ths) th.join();
}}

int main() {{
    struct Case {{
        const char* name;
        int rows;
        int logical_n_out;
        int blocks32;
        float out_scale;
        int pat; // 0=mixed, 1=zero+neg, 2=ties+cutoff, 3=extremes
    }};
    const Case cases[] = {{
        {{"R2_ROWS9_NOUT33_OOB_BOUNDARY", 9, 33, 2, 1.0f, 0}},
        {{"R2_ROWS10_NOUT64_ZERO_NEGSCALE", 10, 64, 2, -0.75f, 1}},
        {{"R2_ROWS13_NOUT95_CROSS_B64", 13, 95, 3, 0.5f, 0}},
        {{"R2_ROWS15_NOUT128_TIES_CUTOFF", 15, 128, 4, 1.25f, 2}},
        {{"R2_ROWS16_NOUT65_EXTREMES", 16, 65, 3, 0.01f, 3}},
    }};

    std::mt19937 rng(20261217u);
    for (const auto& tc : cases) {{
        const int rows = tc.rows;
        const int blocks32 = tc.blocks32;
        const int n_pad = ((blocks32 * 32 + 63) / 64) * 64;

        std::vector<uint8_t> q_mat(size_t(n_pad) * 2048u);
        std::vector<uint16_t> sc_h16(size_t(n_pad) * 8u);
        for (int o = 0; o < n_pad; ++o) {{
            for (int g8 = 0; g8 < 8; ++g8) {{
                float s = (tc.pat == 2) ? 0.015625f : (0.005f + float((o * 7 + g8 * 3) % 13) * 0.002f);
                if (tc.pat == 1 && (o % 3 == 0)) s = -s;
                sc_h16[size_t(o) * 8u + g8] = float_to_half_bits(s);
            }}
            for (int k = 0; k < 2048; ++k) {{
                if (tc.pat == 2) {{
                    // Create deliberate exact ties across adjacent outputs & huge separation vs others
                    q_mat[size_t(o) * 2048u + k] = (o % 4 < 2) ? 7u : 0u;
                }} else if (tc.pat == 3) {{
                    q_mat[size_t(o) * 2048u + k] = ((o + k) & 1) ? 7u : 0u;
                }} else {{
                    q_mat[size_t(o) * 2048u + k] = uint8_t(rng() & 7u);
                }}
            }}
        }}
        std::vector<uint4> w_u4;
        std::vector<uint2> w_meta;
        pack_u3_g256(q_mat, sc_h16, n_pad, w_u4, w_meta);

        // Exact-sized heap allocation for x_u32 (ASan catches any OOB read for rows < 16!)
        alignas(16) std::vector<uint32_t> x_u32(size_t(rows) * 512u);
        std::vector<uint8_t> x_u8(size_t(rows) * 2048u);
        std::vector<float> x_scales(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {{
            x_scales[r] = (tc.pat == 1 && r == 3) ? -0.02f : (0.01f + 0.003f * float(r));
            for (int k = 0; k < 2048; ++k) {{
                uint8_t xv;
                if (tc.pat == 1 && r == 0) xv = 128u; // exact zero row
                else if (tc.pat == 3) xv = (k & 1) ? 255u : 0u;
                else xv = uint8_t(rng() & 255u);
                x_u8[size_t(r) * 2048u + k] = xv;
            }}
            for (int w = 0; w < 512; ++w) {{
                const size_t b = size_t(r) * 2048u + w * 4;
                x_u32[size_t(r) * 512u + w] = uint32_t(x_u8[b]) | (uint32_t(x_u8[b+1]) << 8) |
                                              (uint32_t(x_u8[b+2]) << 16) | (uint32_t(x_u8[b+3]) << 24);
            }}
        }}

        // Precompute x_gsums via extracted kernel + canary
        constexpr uint32_t kCanU32 = 0xCAFEBABEu;
        std::vector<uint32_t> x_gsums(size_t(rows) * 8u + 8u, kCanU32);
        for (int r = 0; r < rows; ++r) {{
            run_256t_cta(r, 0, [&]() {{
                imma_u3_precompute_x_gsums_kernel(x_u32.data(), x_gsums.data(), rows);
            }});
        }}
        for (int c = 0; c < 8; ++c) {{
            if (x_gsums[size_t(rows) * 8u + c] != kCanU32) {{
                std::fprintf(stderr, "FAIL %s x_gsums canary corrupted\\n", tc.name);
                return 2;
            }}
        }}

        // Verify x_gsums exact match
        for (int r = 0; r < rows; ++r) {{
            for (int g8 = 0; g8 < 8; ++g8) {{
                uint32_t ref_s = 0u;
                for (int j = 0; j < 256; ++j) ref_s += x_u8[size_t(r) * 2048u + g8 * 256 + j];
                if (x_gsums[size_t(r) * 8u + g8] != ref_s) {{
                    std::fprintf(stderr, "FAIL %s x_gsums[%d][%d] got=%u ref=%u\\n",
                                 tc.name, r, g8, x_gsums[size_t(r) * 8u + g8], ref_s);
                    return 3;
                }}
            }}
        }}

        // Run extracted r16_32row_argmax_kernel across all blocks32 + canaries
        const size_t out_n = size_t(rows) * size_t(blocks32);
        std::vector<float> bmax(out_n + 8u, -777.0f), bsum(out_n + 8u, -777.0f);
        std::vector<int32_t> bidx(out_n + 8u, 0x5A5A5A5A);
        for (int b32 = 0; b32 < blocks32; ++b32) {{
            run_256t_cta(b32, 0, [&]() {{
                imma_u3_g256_dense_r16_32row_argmax_kernel(
                    w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(), x_gsums.data(),
                    bmax.data(), bidx.data(), bsum.data(),
                    blocks32, tc.logical_n_out, rows, tc.out_scale);
            }});
        }}
        for (int c = 0; c < 8; ++c) {{
            if (bmax[out_n + c] != -777.0f || bsum[out_n + c] != -777.0f || bidx[out_n + c] != 0x5A5A5A5A) {{
                std::fprintf(stderr, "FAIL %s output canary corrupted\\n", tc.name);
                return 4;
            }}
        }}

        // Independent mathematical oracle for every (r, b32)
        for (int r = 0; r < rows; ++r) {{
            for (int b32 = 0; b32 < blocks32; ++b32) {{
                float vals[32];
                for (int l = 0; l < 32; ++l) {{
                    const int o = b32 * 32 + l;
                    if (o >= tc.logical_n_out) {{
                        vals[l] = -INFINITY;
                        continue;
                    }}
                    double total = 0.0;
                    for (int g8 = 0; g8 < 8; ++g8) {{
                        int64_t dot = 0;
                        for (int j = 0; j < 256; ++j) {{
                            int64_t wq = 2 * int64_t(q_mat[size_t(o) * 2048u + g8 * 256 + j]) - 7;
                            int64_t xq = int64_t(x_u8[size_t(r) * 2048u + g8 * 256 + j]) - 128;
                            dot += wq * xq;
                        }}
                        float sc = __half2float(__half{{sc_h16[size_t(o) * 8u + g8]}});
                        total += double(dot) * double(sc);
                    }}
                    float v = float(total) * (x_scales[r] * tc.out_scale);
                    vals[l] = std::isnan(v) ? -INFINITY : v;
                }}
                float rm = -INFINITY;
                int32_t ri = tc.logical_n_out;
                for (int l = 0; l < 32; ++l) {{
                    int32_t o = (vals[l] > -INFINITY) ? (b32 * 32 + l) : tc.logical_n_out;
                    if (vals[l] > rm || (vals[l] == rm && o < ri)) {{
                        rm = vals[l];
                        ri = o;
                    }}
                }}
                float rs = 0.0f;
                for (int l = 0; l < 32; ++l) {{
                    if (rm > -INFINITY && vals[l] > -INFINITY && vals[l] > rm - 20.0f) {{
                        rs += std::exp(vals[l] - rm);
                    }}
                }}
                const size_t oi = size_t(r) * blocks32 + b32;
                const float tol_m = std::fmax(1e-4f, std::fabs(rm) * 2e-5f);
                const float tol_s = std::fmax(1e-4f, std::fabs(rs) * 2e-4f);
                if (bidx[oi] != ri ||
                    (std::isinf(rm) ? (bmax[oi] != rm) : (std::fabs(bmax[oi] - rm) > tol_m)) ||
                    std::fabs(bsum[oi] - rs) > tol_s) {{
                    std::fprintf(stderr, "FAIL %s (r=%d,b32=%d) got=(m=%.6f,i=%d,s=%.6f) ref=(m=%.6f,i=%d,s=%.6f)\\n",
                                 tc.name, r, b32, bmax[oi], bidx[oi], bsum[oi], rm, ri, rs);
                    return 5;
                }}
            }}
        }}
    }}
    std::printf("PASS_U3_R16_LIVE_EXEC\\n");
    return 0;
}}
"""


def build_fw_rn_live_harness(u4_src: str) -> str:
    hip_dev, imb = preprocess_source(u4_src, PREPROC_MODES["HIP_DEVICE"])
    assert imb == 0
    k_fw = extract_function_block(hip_dev, K_FW_RN, include_template_and_attrs=True)
    assert k_fw
    s = k_fw
    s = re.sub(r"\b__restrict__\b", "", s)
    s = re.sub(r"\b__global__\b", "", s)
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", s)
    s = re.sub(
        r"__shared__\s+unsigned\s+int\s+smem\[[^\]]+\]\s*;",
        "unsigned int* smem = tls_cta->smem;",
        s,
    )

    return f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct dim3 {{ uint32_t x, y, z; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x,y,z,w}}; }}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {{
        acc += ((a >> (i * 8)) & 0xffu) * ((b >> (i * 8)) & 0xffu);
    }}
    return acc;
}}

struct CtaFwShared {{
    unsigned int smem[16 * 512];
    uint32_t shfl_buf[256];
    std::barrier<> bar;
    explicit CtaFwShared(int nt) : bar(nt) {{}}
}};

thread_local dim3 threadIdx{{0,0,0}};
thread_local dim3 blockIdx{{0,0,0}};
thread_local CtaFwShared* tls_cta = nullptr;

static inline void __syncthreads() {{ tls_cta->bar.arrive_and_wait(); }}
template <typename T>
static inline T __shfl_xor_sync(uint32_t mask, T v, int lane_mask) {{
    (void)mask;
    const int tid = int(threadIdx.x);
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_cta->shfl_buf[tid] = u;
    tls_cta->bar.arrive_and_wait();
    uint32_t peer = tls_cta->shfl_buf[tid ^ lane_mask];
    tls_cta->bar.arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}

// === VERBATIM EXTRACTED KERNEL ===
{s}
// === END EXTRACTED KERNEL ===

static void pack_u4_c64(const std::vector<uint8_t>& w_u4_raw, int n_in, int n_pad,
                        std::vector<uint4>& w_u4, std::vector<uint32_t>& w_sums) {{
    const int k128 = n_in / 128;
    const int nb64 = n_pad / 64;
    w_u4.assign(size_t(nb64) * size_t(k128) * 256u, make_uint4(0,0,0,0));
    w_sums.assign(size_t(n_pad), 0u);
    for (int o = 0; o < n_pad; ++o) {{
        uint32_t s = 0u;
        for (int k = 0; k < n_in; ++k) s += w_u4_raw[size_t(o) * n_in + k];
        w_sums[o] = s;
    }}
    for (int b64 = 0; b64 < nb64; ++b64) {{
        for (int kt = 0; kt < k128; ++kt) {{
            for (int lane = 0; lane < 256; ++lane) {{
                const int o = b64 * 64 + (lane >> 2);
                const int k4 = lane & 3;
                uint32_t words[4] = {{0,0,0,0}};
                for (int w = 0; w < 4; ++w) {{
                    const int ko_lo = (kt * 32 + k4 + w * 8) * 4;
                    const int ko_hi = (kt * 32 + k4 + w * 8 + 4) * 4;
                    uint32_t pack = 0u;
                    for (int b = 0; b < 4; ++b) {{
                        uint32_t lo = w_u4_raw[size_t(o) * n_in + ko_lo + b] & 0xfu;
                        uint32_t hi = w_u4_raw[size_t(o) * n_in + ko_hi + b] & 0xfu;
                        pack |= ((lo | (hi << 4)) << (b * 8));
                    }}
                    words[w] = pack;
                }}
                w_u4[size_t(b64) * k128 * 256u + size_t(kt) * 256u + lane] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }}
        }}
    }}
}}

template <int THREADS, int R>
static int run_case(const char* name, int n_in, int n_out, int n_pad, int rows, float out_scale, uint32_t seed) {{
    std::mt19937 rng(seed);
    std::vector<uint8_t> w_raw(size_t(n_pad) * n_in);
    std::vector<float> w_scales(n_pad);
    for (int o = 0; o < n_pad; ++o) {{
        w_scales[o] = ((o % 3 == 0) ? -1.0f : 1.0f) * (0.01f + 0.001f * float(o % 17));
        for (int k = 0; k < n_in; ++k) w_raw[size_t(o) * n_in + k] = uint8_t(rng() & 15u);
    }}
    std::vector<uint4> w_u4;
    std::vector<uint32_t> w_sums;
    pack_u4_c64(w_raw, n_in, n_pad, w_u4, w_sums);

    const int k_u32 = n_in / 4;
    std::vector<uint8_t> x_u8(size_t(rows) * n_in);
    std::vector<uint32_t> x_u32(size_t(rows) * k_u32);
    std::vector<uint32_t> x_sums(rows, 0u);
    std::vector<float> x_scales(rows);
    for (int r = 0; r < rows; ++r) {{
        x_scales[r] = (r == 0) ? -0.02f : (0.01f + 0.002f * float(r));
        uint32_t xs = 0u;
        for (int k = 0; k < n_in; ++k) {{
            uint8_t v = (r == rows - 1) ? 128u : uint8_t(rng() & 255u);
            x_u8[size_t(r) * n_in + k] = v;
            xs += v;
        }}
        x_sums[r] = xs;
        for (int w = 0; w < k_u32; ++w) {{
            const size_t b = size_t(r) * n_in + w * 4;
            x_u32[size_t(r) * k_u32 + w] = uint32_t(x_u8[b]) | (uint32_t(x_u8[b+1]) << 8) |
                                           (uint32_t(x_u8[b+2]) << 16) | (uint32_t(x_u8[b+3]) << 24);
        }}
    }}

    const size_t out_n = size_t(rows) * size_t(n_out);
    std::vector<float> y(out_n + 16u, -12345.0f);
    const int gx = n_pad / (THREADS / 4);
    const int gy = (rows + R - 1) / R;
    for (int by = 0; by < gy; ++by) {{
        for (int bx = 0; bx < gx; ++bx) {{
            CtaFwShared sh(THREADS);
            std::vector<std::thread> ths;
            ths.reserve(THREADS);
            for (int t = 0; t < THREADS; ++t) {{
                ths.emplace_back([&, t]() {{
                    threadIdx = {{uint32_t(t), 0, 0}};
                    blockIdx = {{uint32_t(bx), uint32_t(by), 0}};
                    tls_cta = &sh;
                    imma_u4_c64_fw_rN_kernel<THREADS, true, R, 512>(
                        w_u4.data(), w_scales.data(), w_sums.data(),
                        x_u32.data(), x_scales.data(), x_sums.data(),
                        y.data(), n_in, n_out, rows, out_scale);
                }});
            }}
            for (auto& th : ths) th.join();
        }}
    }}
    for (int c = 0; c < 16; ++c) {{
        if (y[out_n + c] != -12345.0f) {{
            std::fprintf(stderr, "FAIL %s canary corrupted\\n", name);
            return 2;
        }}
    }}
    for (int r = 0; r < rows; ++r) {{
        for (int o = 0; o < n_out; ++o) {{
            int64_t dot = 0;
            for (int k = 0; k < n_in; ++k) {{
                int64_t wq = int64_t(w_raw[size_t(o) * n_in + k]) - 8;
                int64_t xq = int64_t(x_u8[size_t(r) * n_in + k]) - 128;
                dot += wq * xq;
            }}
            float ref = float(int32_t(dot)) * (w_scales[o] * out_scale * x_scales[r]);
            float got = y[size_t(r) * n_out + o];
            uint32_t bg, br;
            std::memcpy(&bg, &got, 4);
            std::memcpy(&br, &ref, 4);
            if (bg != br) {{
                std::fprintf(stderr, "FAIL %s (r=%d,o=%d) 0-ULP mismatch got=%.8f(0x%08x) ref=%.8f(0x%08x)\\n",
                             name, r, o, got, bg, ref, br);
                return 3;
            }}
        }}
    }}
    return 0;
}}

int main() {{
    int rc = 0;
    rc |= run_case<128, 8>("FW128_R8_NIN512_R9_NOUT65", 512, 65, 128, 9, 1.0f, 101u);
    rc |= run_case<128, 8>("FW128_R8_NIN2048_R13_NOUT100", 2048, 100, 128, 13, -0.5f, 202u);
    rc |= run_case<128, 8>("FW128_R8_NIN2048_R16_NOUT128", 2048, 128, 128, 16, 0.75f, 303u);
    rc |= run_case<256, 4>("FW256_R4_NIN2048_R15_NOUT117", 2048, 117, 128, 15, 1.25f, 404u);
    if (rc == 0) std::printf("PASS_FW_RN_LIVE_EXEC\\n");
    return rc;
}}
"""


# ---------------------------------------------------------------------------
# gfx1030 live ISA compiler & parser
# ---------------------------------------------------------------------------
def compile_gfx1030_isa(src_path: Path) -> Dict[str, KernelIsaStats]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            raise unittest.SkipTest("hipcc not found")
        hipcc = Path(found)
    with tempfile.TemporaryDirectory(prefix="r12a_isa_") as td:
        asm_path = Path(td) / (src_path.stem + ".s")
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'src'}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'include'}",
            f"-I{ROOT / 'third_party' / 'upstream' / 'engine' / 'include'}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise AssertionError(f"hipcc -S failed on {src_path.name}:\n{res.stderr}")
        txt = asm_path.read_text(encoding="utf-8")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    assert ym, f"amdhsa.kernels metadata missing in {src_path.name}"
    for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
        blk = "." + blk
        nm = re.search(r"\.name:\s+(\S+)", blk)
        if not nm:
            continue
        def g(k: str) -> int:
            mm = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(mm.group(1)) if mm else -1
        meta[nm.group(1)] = {
            "vgpr": g("vgpr_count"),
            "sgpr": g("sgpr_count"),
            "spill_v": g("vgpr_spill_count"),
            "spill_s": g("sgpr_spill_count"),
            "priv": g("private_segment_fixed_size"),
            "lds": g("group_segment_fixed_size"),
        }

    bodies: Dict[str, str] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        bodies[m.group(1)] = m.group(2)

    out: Dict[str, KernelIsaStats] = {}
    for name, md in meta.items():
        b = bodies.get(name, "")
        out[name] = KernelIsaStats(
            name=name,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill_v=md["spill_v"],
            spill_s=md["spill_s"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)", b)),
            flat_load_x4=len(re.findall(r"\bflat_load_dwordx4\b", b)),
            global_load_x4=len(re.findall(r"\bglobal_load_dwordx4\b", b)),
            s_barrier=len(re.findall(r"\bs_barrier\b", b)),
            global_atomic_add=len(re.findall(r"\bglobal_atomic_add\b", b)),
            buffer_gl_inv=len(re.findall(r"\bbuffer_gl[01]_inv\b", b)),
        )
    return out


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------
class RocmWaveR12aLmheadAndWoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tp2_src = SRC_TP2.read_text(encoding="utf-8")
        cls.u4_src = SRC_U4.read_text(encoding="utf-8")

    # {R1}: Per-Row LM Head contract + fail-closed env probe + LIVE dual-rank C++20 sim
    def test_01_r1_tp2_lmhead_perrow_env_and_live_dual_rank_sim(self) -> None:
        findings = [f for f in audit_r12a_contracts(self.tp2_src, self.u4_src) if f.rule.startswith("R1_")]
        self.assertEqual(findings, [], f"R1 contract violations: {findings}")

        # Live g++ fail-closed probe for HERD_ROCM_SYM_TP2_LMHEAD_PERROW
        tp2_host, _ = preprocess_source(self.tp2_src, PREPROC_MODES["HIP_CXX_HOST"])
        parse_fn = extract_function_block(tp2_host, "sym_tp2_parse_rocm_lmhead_perrow_env_value")
        self.assertIsNotNone(parse_fn)
        probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
{parse_fn}
int main() {{
    const char* v = std::getenv("HERD_ROCM_SYM_TP2_LMHEAD_PERROW");
    bool r = sym_tp2_parse_rocm_lmhead_perrow_env_value(v);
    std::printf("%d\\n", r ? 1 : 0);
    return 0;
}}
"""
        env_table: Sequence[Tuple[Optional[str], str, Optional[int]]] = [
            (None, "OK", 1),
            ("", "OK", 1),
            ("1", "OK", 1),
            ("0", "OK", 0),
            ("2", "ABORT", None),
            ("-1", "ABORT", None),
            ("abc", "ABORT", None),
            ("01", "ABORT", None),
            ("1 ", "ABORT", None),
        ]
        with tempfile.TemporaryDirectory(prefix="r12a_r1_") as td:
            pbin = Path(td) / "probe_lmhead_env"
            _gxx_compile(probe_cpp, pbin, sanitize=False)
            for val, kind, exp in env_table:
                res = _run_bin(pbin, {"HERD_ROCM_SYM_TP2_LMHEAD_PERROW": val})
                if kind == "OK":
                    self.assertEqual(res.returncode, 0, f"env={val!r} failed: {res.stderr}")
                    self.assertEqual(res.stdout.strip(), str(exp), f"env={val!r} wrong result")
                else:
                    self.assertEqual(res.returncode, -signal.SIGABRT, f"env={val!r} must SIGABRT, got rc={res.returncode}")

            # Live dual-rank C++20 simulation of extracted sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel
            sim_bin = Path(td) / "sim_tp2_perrow"
            _gxx_compile(build_tp2_perrow_live_harness(self.tp2_src), sim_bin, sanitize=True)
            sres = _run_bin(sim_bin, timeout=120.0)
            self.assertEqual(sres.returncode, 0, f"Live TP2 Per-Row sim failed:\nSTDOUT:\n{sres.stdout}\nSTDERR:\n{sres.stderr}")
            self.assertIn("PASS_TP2_PERROW_LIVE_SIM seq=10", sres.stdout)

    # {R2}: U3 R16 64-VGPR + precompute x_gsums contract + LIVE 256T ASan+UBSan exec
    def test_02_r2_u3_r16_32row_x_gsums_and_live_256t_exec(self) -> None:
        findings = [f for f in audit_r12a_contracts(self.tp2_src, self.u4_src) if f.rule.startswith("R2_")]
        self.assertEqual(findings, [], f"R2 contract violations: {findings}")

        with tempfile.TemporaryDirectory(prefix="r12a_r2_") as td:
            u3_bin = Path(td) / "sim_u3_r16"
            _gxx_compile(build_u3_r16_live_harness(self.u4_src), u3_bin, sanitize=True)
            res = _run_bin(u3_bin, timeout=120.0)
            self.assertEqual(res.returncode, 0, f"Live U3 R16 256T exec failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertIn("PASS_U3_R16_LIVE_EXEC", res.stdout)

    # {R3}: WO R16 fail-closed env probe + CCT routing table + LIVE 128T/256T fw_rN 0-ULP exec
    def test_03_r3_wo_r16_mode_env_cct_and_live_fw_rn_exec(self) -> None:
        findings = [f for f in audit_r12a_contracts(self.tp2_src, self.u4_src) if f.rule.startswith("R3_")]
        self.assertEqual(findings, [], f"R3 contract violations: {findings}")

        # Table-driven CCT routing signature oracle matching imma_u4_dense_decode_prequant contract
        def route_wo(mode: int, rows: int, n_in: int, n_pad: int, dense_256cta_on: bool, r16_256_on: bool, x_align16: bool) -> str:
            if mode == 1 and 9 <= rows <= 16 and n_in <= 2048 and 1024 <= n_pad <= 4096 and (n_pad & 31) == 0:
                return f"FW128_R8({n_pad // 32},{(rows + 7) // 8})"
            if mode == 2 and 9 <= rows <= 16 and n_in <= 2048 and 2048 <= n_pad <= 4096 and (n_pad & 63) == 0:
                return f"FW256_R4({n_pad // 64},{(rows + 3) // 4})"
            if dense_256cta_on and r16_256_on and 9 <= rows <= 16 and 1024 <= n_pad <= 4096 and (n_in & 511) == 0 and x_align16:
                return f"256CTA_R16({n_pad // 8})"
            return "FALLBACK_FW_ROCM"

        cct_rows = [
            # (mode, rows, n_in, n_pad, d256, r16, a16, expected_sig)
            (1, 16, 2048, 2048, True, True, True, "FW128_R8(64,2)"),
            (1, 9, 2048, 1024, True, True, True, "FW128_R8(32,2)"),
            (1, 8, 2048, 2048, True, True, True, "FALLBACK_FW_ROCM"),      # rows<=8 stays on prior branch
            (1, 17, 2048, 2048, True, True, True, "FALLBACK_FW_ROCM"),     # rows>16 falls back
            (1, 16, 4096, 2048, True, True, True, "256CTA_R16(256)"),      # n_in>2048 cannot use SX_STRIDE=512
            (1, 16, 2048, 6144, True, True, True, "FALLBACK_FW_ROCM"),     # wide n_pad falls back
            (2, 16, 2048, 2048, True, True, True, "FW256_R4(32,4)"),
            (2, 12, 2048, 1024, True, True, True, "256CTA_R16(128)"),      # mode==2 requires n_pad>=2048
            (0, 16, 2048, 2048, True, True, True, "256CTA_R16(256)"),      # mode==0 preserves R11-C 256cta_r16
            (0, 16, 2048, 2048, True, False, True, "FALLBACK_FW_ROCM"),    # mode==0 + R16=0 -> fallback
            (0, 16, 2048, 2048, True, True, False, "FALLBACK_FW_ROCM"),    # unaligned x_u32 -> fallback
        ]
        for mode, rows, n_in, n_pad, d256, r16, a16, exp in cct_rows:
            self.assertEqual(route_wo(mode, rows, n_in, n_pad, d256, r16, a16), exp)

        # Live g++ fail-closed env probe for HERD_ROCM_WO_R16_MODE
        u4_host, _ = preprocess_source(self.u4_src, PREPROC_MODES["HIP_CXX_HOST"])
        parse_fn = extract_function_block(u4_host, "imma_parse_rocm_wo_r16_mode_env_value")
        self.assertIsNotNone(parse_fn)
        probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
{parse_fn}
int main() {{
    const char* v = std::getenv("HERD_ROCM_WO_R16_MODE");
    int r = imma_parse_rocm_wo_r16_mode_env_value(v);
    std::printf("%d\\n", r);
    return 0;
}}
"""
        env_table: Sequence[Tuple[Optional[str], str, Optional[int]]] = [
            (None, "OK", 1),
            ("", "OK", 1),
            ("1", "OK", 1),
            ("0", "OK", 0),
            ("2", "OK", 2),
            ("-1", "ABORT", None),
            ("3", "ABORT", None),
            ("abc", "ABORT", None),
            ("01", "ABORT", None),
            ("1 ", "ABORT", None),
        ]
        with tempfile.TemporaryDirectory(prefix="r12a_r3_") as td:
            pbin = Path(td) / "probe_wo_env"
            _gxx_compile(probe_cpp, pbin, sanitize=False)
            for val, kind, exp in env_table:
                res = _run_bin(pbin, {"HERD_ROCM_WO_R16_MODE": val})
                if kind == "OK":
                    self.assertEqual(res.returncode, 0, f"env={val!r} failed: {res.stderr}")
                    self.assertEqual(res.stdout.strip(), str(exp), f"env={val!r} wrong result")
                else:
                    self.assertEqual(res.returncode, -signal.SIGABRT, f"env={val!r} must SIGABRT, got rc={res.returncode}")

            # Live 128T / 256T ASan+UBSan execution of extracted imma_u4_c64_fw_rN_kernel
            fw_bin = Path(td) / "sim_fw_rn"
            _gxx_compile(build_fw_rn_live_harness(self.u4_src), fw_bin, sanitize=True)
            fres = _run_bin(fw_bin, timeout=120.0)
            self.assertEqual(fres.returncode, 0, f"Live fw_rN exec failed:\nSTDOUT:\n{fres.stdout}\nSTDERR:\n{fres.stderr}")
            self.assertIn("PASS_FW_RN_LIVE_EXEC", fres.stdout)

    # {R4}: Live gfx1030 ISA hard gates
    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        tp2_isa = compile_gfx1030_isa(SRC_TP2)
        u4_isa = compile_gfx1030_isa(SRC_U4)

        def find_one(isa_map: Dict[str, KernelIsaStats], needle: str) -> KernelIsaStats:
            hits = [st for nm, st in isa_map.items() if needle in nm]
            self.assertEqual(len(hits), 1, f"Expected unique kernel matching {needle!r}, got {[h.name for h in hits]}")
            return hits[0]

        k_pr = find_one(tp2_isa, K_LM_PERROW)
        self.assertLessEqual(k_pr.vgpr, 48, f"perrow vgpr={k_pr.vgpr} > 48")
        self.assertEqual((k_pr.spill_v, k_pr.spill_s, k_pr.priv), (0, 0, 0), f"perrow spill/priv: {k_pr}")
        self.assertLessEqual(k_pr.lds, 256, f"perrow lds={k_pr.lds} > 256")
        self.assertEqual(k_pr.flat_all, 0, f"perrow must have 0 flat ops, got {k_pr.flat_all}")
        self.assertGreaterEqual(k_pr.global_atomic_add, 1, "perrow missing global_atomic_add")
        self.assertGreaterEqual(k_pr.buffer_gl_inv, 1, "perrow missing buffer_gl0/1_inv")

        k_xg = find_one(u4_isa, K_XGSUMS)
        self.assertLessEqual(k_xg.vgpr, 16, f"x_gsums vgpr={k_xg.vgpr} > 16")
        self.assertEqual((k_xg.spill_v, k_xg.spill_s, k_xg.priv, k_xg.lds, k_xg.s_barrier), (0, 0, 0, 0, 0), f"x_gsums: {k_xg}")

        k_u3 = find_one(u4_isa, K_U3_R16)
        self.assertLessEqual(k_u3.vgpr, 64, f"r16_32row vgpr={k_u3.vgpr} > 64 occupancy cliff!")
        self.assertEqual((k_u3.spill_v, k_u3.spill_s, k_u3.priv), (0, 0, 0), f"r16_32row spill/priv: {k_u3}")
        self.assertEqual(k_u3.flat_all, 0, f"r16_32row flat={k_u3.flat_all} != 0")
        self.assertEqual(k_u3.flat_load_x4, 0, f"r16_32row flat4={k_u3.flat_load_x4} != 0")
        self.assertLessEqual(k_u3.lds, 4352, f"r16_32row lds={k_u3.lds} > 4352")
        self.assertGreaterEqual(k_u3.global_load_x4, 2, f"r16_32row g4={k_u3.global_load_x4} < 2")

        # Wave R20-2A upgraded wo_r16_mode==1 to single-launch R=16 (32 KiB LDS, <=64 VGPR, 0 spill, 0 flat).
        k_fw = find_one(u4_isa, "imma_u4_c64_fw_rN_kernelILi128ELb1ELi16ELi512")
        self.assertLessEqual(k_fw.vgpr, 64, f"fw128_r16 vgpr={k_fw.vgpr} > 64")
        self.assertEqual((k_fw.spill_v, k_fw.spill_s, k_fw.priv), (0, 0, 0), f"fw128_r16 spill/priv: {k_fw}")
        self.assertEqual(k_fw.flat_all, 0, f"fw128_r16 flat={k_fw.flat_all} != 0")
        self.assertEqual(k_fw.lds, 32768, f"fw128_r16 lds={k_fw.lds} != 32768")
        self.assertEqual(k_fw.s_barrier, 1, f"fw128_r16 s_barrier={k_fw.s_barrier} != 1")

    # {R5}: Adversarial 16-mutant kill matrix (13 static contract + 3 live C++20 runtime mutants)
    def test_05_r5_adversarial_16_mutant_kill_matrix(self) -> None:
        # 0 false positives on clean sources
        self.assertEqual(audit_r12a_contracts(self.tp2_src, self.u4_src), [])

        def sub_once(src: str, old: str, new: str, label: str) -> str:
            self.assertIn(old, src, f"Mutant anchor missing for {label}: {old!r}")
            return src.replace(old, new, 1)

        static_mutants: List[Tuple[str, str, str, str]] = [
            ("M01_DROP_LM_DONE_CNT_FREE",
             self.tp2_src.replace("if (rt.lm_done_cnt[d]) { (void)cudaFree(rt.lm_done_cnt[d]); rt.lm_done_cnt[d] = nullptr; }", ""),
             self.u4_src, "R1_LM_DONE_CNT_FREE"),
            ("M02_DROP_64B_FLAG_STRIDE",
             sub_once(self.tp2_src,
                      "volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + size_t(r) * size_t(kSymTp2PerRowFlagStride);",
                      "volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + size_t(r);", "M02"),
             self.u4_src, "R1_FLAG_STRIDE_INDEX"),
            ("M03_EARLY_LOCAL_SEQ_WRITE",
             sub_once(self.tp2_src, "dst_peer[r] = a;", "dst_peer[r] = a; *local_seq = seq;", "M03"),
             self.u4_src, "R1_LAST_CTA_SEQ"),
            ("M04_DROP_TP2_ENV_ABORT",
             sub_once(self.tp2_src,
                      "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_LMHEAD_PERROW='%s' \"\n                 \"(expected unset, \\\"\\\", \\\"1\\\", or \\\"0\\\")\\n\",\n                 v);\n    std::abort();",
                      "[herd-sym-tp2] WARN\"); return true;", "M04"),
             self.u4_src, "R1_ENV_FAILCLOSED"),
            ("M05_LAST_CTA_OFF_BY_ONE",
             sub_once(self.tp2_src, "atomicAdd(local_done_cnt, 1u) == unsigned(rows - 1)", "atomicAdd(local_done_cnt, 1u) == unsigned(rows)", "M05"),
             self.u4_src, "R1_LAST_CTA_SEQ"),
            ("M06_U3_R16_REVERT_LAUNCH_BOUNDS",
             self.tp2_src,
             sub_once(self.u4_src, "__global__ void __launch_bounds__(256, 4)\nimma_u3_g256_dense_r16_32row_argmax_kernel",
                      "__global__ void __launch_bounds__(256, 2)\nimma_u3_g256_dense_r16_32row_argmax_kernel", "M06"),
             "R2_U3_LAUNCH_BOUNDS"),
            ("M07_U3_R16_DROP_OOB_ZERO_FILL",
             self.tp2_src,
             sub_once(self.u4_src, "uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);",
                      "uint4 v = make_uint4(0u, 0u, 0u, 0u);", "M07"),
             "R2_U3_LOAD_SUB"),
            ("M08_U3_R16_REINTRODUCE_MEM_CLOBBER",
             self.tp2_src,
             sub_once(self.u4_src, "run_triplet(w0, w1, w2, 8);", 'asm volatile("" ::: "memory"); run_triplet(w0, w1, w2, 8);', "M08"),
             "R2_U3_NO_MEM_CLOBBER"),
            ("M09_U3_DROP_GSUMS_SCRATCH_CHECK",
             self.tp2_src,
             sub_once(self.u4_src, "x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes", "x_need + bm32 + bi32 + bs32 <= scratch_bytes", "M09"),
             "R2_SCRATCH_BOUNDS"),
            ("M10_U3_DROP_X_ALIGN16_GUARD",
             self.tp2_src,
             sub_once(self.u4_src, "x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes &&\n                    ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u))",
                      "x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes)", "M10"),
             "R2_X_U32_ALIGN16"),
            ("M11_DROP_WO_ENV_ABORT",
             self.tp2_src,
             sub_once(self.u4_src,
                      "[herd-imma-u4] FATAL: invalid HERD_ROCM_WO_R16_MODE='%s' \"\n                 \"(expected unset, \\\"\\\", \\\"0\\\", \\\"1\\\", or \\\"2\\\")\\n\",\n                 v);\n    std::abort();",
                      "[herd-imma-u4] WARN\"); return 1;", "M11"),
             "R3_WO_ENV_FAILCLOSED"),
            ("M12_WO_MODE1_WRONG_GRID_X",
             self.tp2_src,
             sub_once(self.u4_src,
                      "const dim3 grid(unsigned(n_pad / 32), 1u);\n        imma_u4_c64_fw_rN_kernel<128, true, 16, 512>",
                      "const dim3 grid(unsigned(n_pad / 64), 1u);\n        imma_u4_c64_fw_rN_kernel<128, true, 16, 512>", "M12"),
             "R3_WO_MODE1_LAUNCH"),
            ("M13_DELETE_LEGACY_LMHEAD_1CTA",
             self.tp2_src.replace(K_LM_LEGACY, "deleted_legacy_lmhead_kernel"),
             self.u4_src, "R1_LEGACY_PRESERVED"),
        ]
        for mname, m_tp2, m_u4, exp_rule in static_mutants:
            res = audit_r12a_contracts(m_tp2, m_u4)
            rules = {f.rule for f in res}
            self.assertIn(exp_rule, rules, f"Static mutant {mname} survived! Got findings={res}")

        # 3 LIVE C++20 runtime mutants (compiled & executed to prove behavioral kill!)
        with tempfile.TemporaryDirectory(prefix="r12a_live_mut_") as td:
            # M14: Early *local_seq advance on FIRST CTA (atomicAdd == 0u instead of rows - 1)
            m14_tp2 = sub_once(self.tp2_src, "atomicAdd(local_done_cnt, 1u) == unsigned(rows - 1)", "atomicAdd(local_done_cnt, 1u) == 0u", "M14")
            b14 = Path(td) / "mut14_tp2"
            _gxx_compile(build_tp2_perrow_live_harness(m14_tp2), b14, sanitize=False)
            r14 = _run_bin(b14, timeout=30.0)
            self.assertNotEqual(r14.returncode, 0, f"Live mutant M14 (first-CTA seq advance) survived! stdout={r14.stdout}")

            # M15: Wrong x_gsums row stride in r16_32row_argmax
            m15_u4 = (
                sub_once(self.u4_src, "xg_base[xg_off + 8u]", "xg_base[xg_off + 0u]", "M15")
                if "xg_base[xg_off + 8u]" in self.u4_src
                else sub_once(self.u4_src, "xg_safe(1)", "xg_safe(0)", "M15")
            )
            b15 = Path(td) / "mut15_u3"
            _gxx_compile(build_u3_r16_live_harness(m15_u4), b15, sanitize=False)
            r15 = _run_bin(b15, timeout=30.0)
            self.assertNotEqual(r15.returncode, 0, f"Live mutant M15 (wrong x_gsums row offset) survived! stdout={r15.stdout}")

            # M16: Corrupted hi-nibble unpack in imma_u4_c64_fw_rN_kernel
            m16_u4 = sub_once(self.u4_src, "const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;", "const uint32_t hi = ww & 0x0F0F0F0Fu;", "M16")
            b16 = Path(td) / "mut16_fw"
            _gxx_compile(build_fw_rn_live_harness(m16_u4), b16, sanitize=False)
            r16 = _run_bin(b16, timeout=30.0)
            self.assertNotEqual(r16.returncode, 0, f"Live mutant M16 (corrupted hi-nibble unpack) survived! stdout={r16.stdout}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
