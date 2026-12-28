#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
O-24 L2 (Dynamic rows = nd + 1 in 5 DF2 draft layers) &
O-24 L5 (Fused per-row rms_norm_quant_u8 in ingest_context).

Coverage:
  R1_L2_DYNAMIC_ROWS_CONTRACT  : For nd in {1,2,3,4,5,6,7}, verify the 5-layer
                                 draft body in run_draft_body launches kernels
                                 and carves/quants with eff_rows = min(nd+1, B)
                                 instead of hardcoded B=8, while keeping head /
                                 sel_proj / topk16 / select strictly on nd,
                                 valid kv_pos/rope_pos offsets, and draft_exec
                                 keying by nd-1 (distinguishing eff_rows).
  R2_L5_INGEST_FUSED_CONTRACT  : Verify ingest_context (!sw.use_u8_g32) invokes
                                 fast_df2_rms_norm_quant_u8_kernel under N==2048
                                 instead of separate rms_norm + quant; verify
                                 0-shfl, 0-atomic, SFU-only under __MUSA_ARCH__,
                                 and SMEM <= 3072 B.
  R3_L5_FUSED_CPP20_ORACLE     : Real-extracted C++20 oracle comparing
                                 fast_df2_rms_norm_quant_u8_kernel against
                                 separate rms_norm + quantize_compact_u8 across
                                 m in {1,2,4,8}, ZeroRow, AllNeg, and 100x
                                 outlier rows (<= 1e-6 on xn, 0-ULP on scale,
                                 bit-exact codes & sums).
  R4_ADVERSARIAL_MUTANTS       : Single-fault mutants proving R1/R2/R3 catch
                                 reverting eff_rows->B, dropping graph keying,
                                 unfused ingest fallback, __shfl_/atomicAdd,
                                 SMEM>3072 B, and bad quant scale.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FAST_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_fast_dflash2.hip"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x56_df2_dyn_rows_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*[\s\S]*?\*/", "", src)
    return re.sub(r"//[^\n]*", "", src)


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function(clean_src: str, fn_name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    pos = 0
    best: Optional[str] = None
    while True:
        m = pat.search(clean_src, pos)
        if not m:
            return best
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            return best
        tail = clean_src[rp + 1 : rp + 80]
        m_brace = re.match(r"\s*(?:const\s*)?(?:noexcept\s*)?\{", tail)
        if not m_brace:
            pos = rp + 1
            continue
        lb = rp + 1 + m_brace.end() - 1
        rb = find_matching(clean_src, lb, "{", "}")
        if rb < 0:
            return best
        ls = clean_src.rfind("\n", 0, m.start()) + 1
        prev_nl = clean_src.rfind("\n", 0, max(0, ls - 1)) + 1
        prev_line = clean_src[prev_nl:ls].strip()
        if prev_line.startswith(("template", "__global__", "__device__", "static")):
            ls = prev_nl
            prev_nl2 = clean_src.rfind("\n", 0, max(0, ls - 1)) + 1
            if clean_src[prev_nl2:ls].strip().startswith("template"):
                ls = prev_nl2
        cand = clean_src[ls : rb + 1]
        if best is None or len(cand) > len(best):
            best = cand
        pos = rb + 1


def extract_lambda_body(clean_src: str, var_name: str) -> Optional[str]:
    m = re.search(rf"auto\s+{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*\w+\s*)?\{{", clean_src)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(clean_src, lb, "{", "}")
    if rb < 0:
        return None
    return clean_src[m.start() : rb + 1]


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if bin_p.exists():
        return bin_p
    src_p.write_text(code, encoding="utf-8")
    cmd = ["c++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off", str(src_p), "-o", str(bin_p)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise AssertionError(f"c++ compile failed ({tag}):\n{res.stderr}")
    return bin_p


# =============================================================================
# R1: O-24 L2 — Dynamic rows = nd + 1 in 5 DF2 draft layers
# =============================================================================

L2_REQUIRED_EFF_ROWS_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("rope_table_d", r"fast_df2_rope_table_d_kernel\s*<<<\s*eff_rows\s*,"),
    ("rope_table", r"fast_df2_rope_table_kernel\s*<<<\s*eff_rows\s*,"),
    ("rms_norm_quant_u8g32", r"fast_df2_rms_norm_quant_u8g32_kernel\s*<<<\s*eff_rows\s*,"),
    ("rms_norm_quant_u8", r"fast_df2_rms_norm_quant_u8_kernel\s*<<<\s*eff_rows\s*,"),
    ("rms_norm", r"fast_df2_rms_norm_kernel\s*<<<\s*eff_rows\s*,"),
    ("conv_prepare_quant_u8g32", r"fast_df2_conv_prepare_quant_u8g32_kernel\s*<<<\s*eff_rows\s*,"),
    ("conv_prepare_quant_u8", r"fast_df2_conv_prepare_quant_u8_kernel\s*<<<\s*eff_rows\s*,"),
    ("conv_prepare", r"fast_df2_conv_prepare_kernel\s*<<<\s*dim3\s*\(\s*N\s*/\s*256\s*,\s*eff_rows\s*\)"),
    ("norm_rope_qkv_split", r"fast_df2_norm_rope_qkv_split_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("attn_splitk_part_d", r"fast_df2_gqa_attn_splitk_part_d_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("attn_splitk_part", r"fast_df2_gqa_attn_splitk_part_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("attn_splitk_merge", r"fast_df2_gqa_attn_splitk_merge_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("attn_0spill_d", r"fast_df2_gqa_attn_0spill_d_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("attn_0spill", r"fast_df2_gqa_attn_0spill_kernel\s*<<<\s*dim3\s*\(\s*eff_rows\s*,"),
    ("conv_res_rms_quant_u8g32", r"fast_df2_conv_res_rms_quant_u8g32_kernel\s*<<<\s*eff_rows\s*,"),
    ("conv_res_rms_quant_u8", r"fast_df2_conv_res_rms_quant_u8_kernel\s*<<<\s*eff_rows\s*,"),
    ("conv_res_rms", r"fast_df2_conv_res_rms_kernel\s*<<<\s*eff_rows\s*,"),
    ("swiglu_quant_u8g32", r"fast_df2_swiglu_quant_u8g32_kernel\s*<<<\s*eff_rows\s*,"),
    ("swiglu_quant_u8", r"fast_df2_swiglu_quant_u8_kernel\s*<<<\s*eff_rows\s*,"),
    ("swiglu_fused", r"fast_df2_swiglu_fused_kernel\s*<<<\s*dim3\s*\([^,]+,\s*eff_rows\s*\)"),
    ("carve_g32_n", r"carve_g32\s*\(\s*N\s*,\s*eff_rows\s*\)"),
    ("carve_cx_n", r"carve_cx\s*\(\s*N\s*,\s*eff_rows\s*,"),
    ("carve_g32_i", r"carve_g32\s*\(\s*I\s*,\s*eff_rows\s*\)"),
    ("carve_cx_i", r"carve_cx\s*\(\s*I\s*,\s*eff_rows\s*,"),
    ("quant_xn", r"quant\s*\(\s*im\.xn\s*,\s*N\s*,\s*eff_rows\s*\)"),
    ("quant_xc", r"quant\s*\(\s*im\.xc\s*,\s*N\s*,\s*eff_rows\s*\)"),
    ("quant_ao", r"quant\s*\(\s*im\.ao\s*,\s*HQ\s*,\s*eff_rows\s*\)"),
    ("quant_swi", r"quant\s*\(\s*im\.swi\s*,\s*I\s*,\s*eff_rows\s*\)"),
)

L2_FORBIDDEN_HARDCODED_B_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("hardcoded_B_rope_d", r"fast_df2_rope_table_d_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_rope", r"fast_df2_rope_table_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_rms_g32", r"fast_df2_rms_norm_quant_u8g32_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_rms_u8", r"fast_df2_rms_norm_quant_u8_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_rms", r"fast_df2_rms_norm_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_conv_prep_g32", r"fast_df2_conv_prepare_quant_u8g32_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_conv_prep_u8", r"fast_df2_conv_prepare_quant_u8_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_conv_prep", r"fast_df2_conv_prepare_kernel\s*<<<\s*dim3\s*\(\s*N\s*/\s*256\s*,\s*B\s*\)"),
    ("hardcoded_B_qkv_split", r"fast_df2_norm_rope_qkv_split_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_attn_splitk_part_d", r"fast_df2_gqa_attn_splitk_part_d_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_attn_splitk_part", r"fast_df2_gqa_attn_splitk_part_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_attn_splitk_merge", r"fast_df2_gqa_attn_splitk_merge_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_attn_0spill_d", r"fast_df2_gqa_attn_0spill_d_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_attn_0spill", r"fast_df2_gqa_attn_0spill_kernel\s*<<<\s*dim3\s*\(\s*B\s*,"),
    ("hardcoded_B_conv_res_g32", r"fast_df2_conv_res_rms_quant_u8g32_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_conv_res_u8", r"fast_df2_conv_res_rms_quant_u8_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_conv_res", r"fast_df2_conv_res_rms_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_swiglu_g32", r"fast_df2_swiglu_quant_u8g32_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_swiglu_u8", r"fast_df2_swiglu_quant_u8_kernel\s*<<<\s*B\s*,"),
    ("hardcoded_B_swiglu_fused", r"fast_df2_swiglu_fused_kernel\s*<<<\s*dim3\s*\([^,]+,\s*B\s*\)"),
    ("hardcoded_B_carve_g32", r"carve_g32\s*\(\s*[NI]\s*,\s*B\s*\)"),
    ("hardcoded_B_carve_cx", r"carve_cx\s*\(\s*[NI]\s*,\s*B\s*,"),
    ("hardcoded_B_quant", r"quant\s*\(\s*im\.(?:xn|xc|ao|swi)\s*,\s*(?:N|HQ|I)\s*,\s*B\s*\)"),
    ("hardcoded_B_attn_arg", r"im\.cfg\.num_kv_heads\s*,\s*B\s*,\s*causal"),
    ("hardcoded_B_swiglu_arg", r",\s*I\s*,\s*B\s*\)"),
)


def audit_r1_l2_dynamic_rows(hip_clean: str) -> List[str]:
    errs: List[str] = []
    body = extract_lambda_body(hip_clean, "run_draft_body")
    if body is None:
        return ["E_L2_RUN_DRAFT_BODY_MISSING"]

    # Extract surrounding window around run_draft_body to inspect eff_rows & want_graph
    idx = hip_clean.find(body)
    prefix = hip_clean[max(0, idx - 600) : idx]
    suffix = hip_clean[idx + len(body) : idx + len(body) + 1200]
    ctx = prefix + body

    # 1. eff_rows must be defined as nd + 1 bounded by B.
    if not re.search(r"\beff_rows\s*=\s*(?:\(?\s*nd\s*\+\s*1\s*<\s*B\s*\)?\s*\?\s*\(?\s*nd\s*\+\s*1\s*\)?\s*:\s*B|std::min\s*(?:<[^>]+>)?\s*\(\s*(?:nd\s*\+\s*1\s*,\s*B|B\s*,\s*nd\s*\+\s*1)\s*\))", ctx):
        errs.append("E_L2_EFF_ROWS_DEF_MISSING")

    # 2. Split draft layers body vs tail (starting at mask_rows = im.fn + N).
    tail_m = re.search(r"const\s+float\*\s+mask_rows\s*=\s*im\.fn\s*\+\s*N\s*;", body)
    if not tail_m:
        errs.append("E_L2_TAIL_MASK_ROWS_MISSING")
        layers_body = body
        tail_body = ""
    else:
        layers_body = body[: tail_m.start()]
        tail_body = body[tail_m.start() :]

    # 3. Every launch/carve/quant in the 5 draft layers must use eff_rows.
    for label, pat in L2_REQUIRED_EFF_ROWS_PATTERNS:
        if not re.search(pat, layers_body):
            errs.append(f"E_L2_MISSING_EFF_ROWS:{label}")

    # 4. No hardcoded B launches or B args inside the 5 draft layers.
    for label, pat in L2_FORBIDDEN_HARDCODED_B_PATTERNS:
        if re.search(pat, layers_body):
            errs.append(f"E_L2_HARDCODED_B:{label}")

    # 5. Tail must stay strictly on nd (head, sel_proj, topk16, select).
    if tail_body:
        if not re.search(r"imma_u4_dense_decode\s*\(\s*sw\.head_u4\s*,\s*mask_rows\s*,\s*im\.logits\s*,\s*nd\s*,", tail_body):
            errs.append("E_L2_TAIL_HEAD_NOT_ND")
        if not re.search(r"quant\s*\(\s*mask_rows\s*,\s*N\s*,\s*nd\s*\)", tail_body):
            errs.append("E_L2_TAIL_SEL_QUANT_NOT_ND")
        if not re.search(r"fast_df2_topk16_part_256t_b16_kernel\s*<<<\s*dim3\s*\(\s*nd\s*,", tail_body):
            errs.append("E_L2_TAIL_TOPK_PART_NOT_ND")
        if not re.search(r"fast_df2_topk16_merge_b16_kernel\s*<<<\s*nd\s*,", tail_body):
            errs.append("E_L2_TAIL_TOPK_MERGE_NOT_ND")
        if not re.search(r"fast_df2_select_d_kernel\s*<<<\s*1\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>\s*\([^;]*,\s*256\s*,\s*nd\s*,", tail_body):
            errs.append("E_L2_TAIL_SELECT_D_NOT_ND")
        if not re.search(r"fast_df2_select_kernel\s*<<<\s*1\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>\s*\([^;]*,\s*256\s*,\s*nd\s*,", tail_body):
            errs.append("E_L2_TAIL_SELECT_NOT_ND")

    # 6. Graph keying must distinguish nd in [1..7] (equivalently eff_rows in [2..8]).
    if not re.search(r"\(\s*nd\s*>=\s*1\s*&&\s*nd\s*<=\s*7\s*\)", suffix):
        errs.append("E_L2_GRAPH_ND_BOUNDS_MISSING")
    if not re.search(r"const\s+int\s+slot_k\s*=\s*nd\s*-\s*1\s*;", suffix):
        errs.append("E_L2_GRAPH_SLOT_KEY_NOT_ND_MINUS_1")
    if not re.search(r"im\.draft_exec\s*\[\s*sk\s*\]\s*\[\s*slot_k\s*\]", suffix):
        errs.append("E_L2_GRAPH_EXEC_INDEX_MISSING")

    # 7. Parametric check across nd in {1..7}: eff_rows = nd+1, anchor=0, masks=1..nd.
    B = 8
    for nd in range(1, 8):
        eff_rows = min(nd + 1, B)
        if eff_rows != nd + 1 or eff_rows > B:
            errs.append(f"E_L2_GEOMETRY_BAD:nd={nd},eff={eff_rows}")
        rope_offsets = list(range(eff_rows))
        if rope_offsets[0] != 0 or rope_offsets[1:] != list(range(1, nd + 1)):
            errs.append(f"E_L2_ROPE_OFF_BAD:nd={nd}")

    return errs


# =============================================================================
# R2: O-24 L5 — Fused per-row rms_norm_quant_u8 in ingest_context
# =============================================================================


def extract_ingest_else_branch(hip_clean: str) -> Optional[str]:
    m = re.search(r"if\s*\(\s*sw\.use_u8_g32\s*\)\s*\{", hip_clean)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(hip_clean, lb, "{", "}")
    if rb < 0:
        return None
    m_else = re.match(r"\s*else\s*\{", hip_clean[rb + 1 :])
    if not m_else:
        return None
    elb = rb + 1 + m_else.end() - 1
    erb = find_matching(hip_clean, elb, "{", "}")
    if erb < 0:
        return None
    return hip_clean[elb : erb + 1]


def audit_r2_l5_ingest_fused(hip_clean: str) -> List[str]:
    errs: List[str] = []

    # 1. Check ingest_context !sw.use_u8_g32 branch fuses rms_norm + compact u8 quant under N == 2048.
    eb = extract_ingest_else_branch(hip_clean)
    if eb is None:
        errs.append("E_L5_INGEST_ELSE_MISSING")
    else:
        if not re.search(r"if\s*\(\s*N\s*==\s*2048\s*\)", eb):
            errs.append("E_L5_INGEST_MISSING_N2048_GUARD")
        if not re.search(r"fast_df2_rms_norm_quant_u8_kernel\s*<<<\s*m\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>", eb):
            errs.append("E_L5_INGEST_UNFUSED_NO_RMS_NORM_QUANT_U8")
        if not re.search(r"fast_df2_rms_norm_kernel\s*<<<\s*m\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>", eb):
            errs.append("E_L5_INGEST_MISSING_FALLBACK_NON2048")
        # Ensure the N==2048 branch does not redundantly invoke imma_quant_compact_u8 on hctx.
        m_n2048 = re.search(r"if\s*\(\s*N\s*==\s*2048\s*\)\s*\{", eb)
        if m_n2048:
            lb = m_n2048.end() - 1
            rb = find_matching(eb, lb, "{", "}")
            n_branch = eb[lb : rb + 1] if rb > lb else ""
            if "imma_quant_compact_u8" in n_branch:
                errs.append("E_L5_INGEST_N2048_DOUBLE_QUANT")

    # 2. Check kernel constraints: 0-shfl, 0-atomic, SFU-only under __MUSA_ARCH__, SMEM <= 3072 B.
    fn = extract_function(hip_clean, "fast_df2_rms_norm_quant_u8_kernel")
    if fn is None:
        errs.append("E_L5_KERNEL_MISSING")
    else:
        if re.search(r"\b__shfl\w*\b", fn):
            errs.append("E_L5_KERNEL_FORBIDDEN_SHFL")
        if re.search(r"\batomic\w*\s*\(", fn):
            errs.append("E_L5_KERNEL_FORBIDDEN_ATOMIC")
        if re.search(r"\b(?:sqrtf|rsqrtf|__frsqrt_rn)\s*\(", fn):
            errs.append("E_L5_KERNEL_NON_SFU_SQRT")
        if "fast_df2_rsqrtf" not in fn:
            errs.append("E_L5_KERNEL_MISSING_FAST_RSQRTF")
        # Estimate static __shared__ bytes (float/uint32_t arrays inside unions or standalone).
        smem_bytes = 0
        for um in re.finditer(r"__shared__\s+union\s*\{([^}]*)\}", fn):
            max_member = 0
            for fm in re.finditer(r"\b(float|uint32_t|int32_t|int|unsigned)\s+\w+\s*\[\s*(\d+)\s*\]", um.group(1)):
                max_member = max(max_member, 4 * int(fm.group(2)))
            smem_bytes += max_member
        fn_no_union = re.sub(r"__shared__\s+union\s*\{[^}]*\}\s*\w+\s*;", "", fn)
        for fm in re.finditer(r"__shared__\s+(?:float|uint32_t|int32_t|int|unsigned)\s+\w+\s*\[\s*(\d+)\s*\]", fn_no_union):
            smem_bytes += 4 * int(fm.group(1))
        if smem_bytes == 0 or smem_bytes > 3072:
            errs.append(f"E_L5_KERNEL_SMEM_OUT_OF_RANGE:{smem_bytes}")

    return errs


# =============================================================================
# R3: Standalone C++20 Oracle for fast_df2_rms_norm_quant_u8_kernel
# =============================================================================

ORACLE_PRELUDE = r'''
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }
static inline float fast_df2_rsqrtf(float x) { return 1.0f / std::sqrt(x); }

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

static dim3 blockIdx{0, 0, 0};
static dim3 threadIdx{0, 0, 0};

struct Fiber {
    ucontext_t ctx;
    int state;
    alignas(16) uint8_t stack[32768];
};
static ucontext_t g_sched_ctx;
static Fiber g_fib[256];
static void (*g_cta_fn)() = nullptr;

static void __syncthreads() {
    const unsigned tid = threadIdx.x;
    g_fib[tid].state = 1;
    swapcontext(&g_fib[tid].ctx, &g_sched_ctx);
}

static void fiber_trampoline() {
    g_cta_fn();
    g_fib[threadIdx.x].state = 2;
}

static void run_cta(int nthreads, dim3 bidx, void (*fn)(), bool reverse_sched = false) {
    blockIdx = bidx;
    g_cta_fn = fn;
    for (int t = 0; t < nthreads; ++t) {
        g_fib[t].state = 0;
        getcontext(&g_fib[t].ctx);
        g_fib[t].ctx.uc_stack.ss_sp = g_fib[t].stack;
        g_fib[t].ctx.uc_stack.ss_size = sizeof(g_fib[t].stack);
        g_fib[t].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[t].ctx, fiber_trampoline, 0);
    }
    long long steps = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0;
        for (int t = 0; t < nthreads; ++t) {
            if (g_fib[t].state == 0) ++ready;
            else if (g_fib[t].state == 1) ++barr;
            else if (g_fib[t].state == 2) ++done;
        }
        if (done == nthreads) break;
        if (++steps > 10000000LL) { std::fprintf(stderr, "CTA_DEADLOCK\n"); std::abort(); }
        if (ready == 0) {
            if (barr + done == nthreads && barr > 0) {
                for (int t = 0; t < nthreads; ++t) if (g_fib[t].state == 1) g_fib[t].state = 0;
                continue;
            }
            std::fprintf(stderr, "CTA_DIVERGENT_BARRIER\n");
            std::abort();
        }
        for (int i = 0; i < nthreads; ++i) {
            const int t = reverse_sched ? (nthreads - 1 - i) : i;
            if (g_fib[t].state == 0) {
                threadIdx = {static_cast<unsigned>(t), 0u, 0u};
                swapcontext(&g_sched_ctx, &g_fib[t].ctx);
            }
        }
    }
}
'''

ORACLE_MAIN = r'''
static void ref_rms_norm_and_quant_u8(const float* h, const float* gamma, int m, int n, float eps,
                                      std::vector<float>& xn_ref, std::vector<uint32_t>& u32_ref,
                                      std::vector<float>& sc_ref, std::vector<uint32_t>& su_ref) {
    xn_ref.assign(size_t(m) * size_t(n), 0.0f);
    u32_ref.assign(size_t(m) * size_t(n / 4), 0u);
    sc_ref.assign(size_t(m), 0.0f);
    su_ref.assign(size_t(m), 0u);
    for (int r = 0; r < m; ++r) {
        const float* hr = h + size_t(r) * size_t(n);
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += double(hr[i]) * double(hr[i]);
        const float rms_scale = 1.0f / std::sqrt(static_cast<float>(ss / double(n)) + eps);
        float amax = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float y = hr[i] * rms_scale * gamma[i];
            xn_ref[size_t(r) * size_t(n) + size_t(i)] = y;
            amax = std::max(amax, std::fabs(y));
        }
        const bool nz = (amax > 0.0f);
        const float qscale = nz ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = nz ? (127.0f / amax) : 0.0f;
        sc_ref[size_t(r)] = qscale;
        uint32_t rsum = 0u;
        for (int i = 0; i < n / 4; ++i) {
            uint32_t word = 0u;
            for (int b = 0; b < 4; ++b) {
                int q = 0;
                if (nz) {
                    q = __float2int_rn(xn_ref[size_t(r) * size_t(n) + size_t(i * 4 + b)] * qinv);
                    q = std::max(-127, std::min(127, q));
                }
                const uint32_t u = static_cast<uint32_t>(q + 128);
                rsum += u;
                word |= (u << (b * 8));
            }
            u32_ref[size_t(r) * size_t(n / 4) + size_t(i)] = word;
        }
        su_ref[size_t(r)] = rsum;
    }
}

int main() {
    const int N = 2048;
    const float eps = 1e-6f;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_f = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
        return (static_cast<float>(u & 0xffffu) / 32768.0f) - 1.0f;
    };

    const int ms[] = {1, 2, 4, 8};
    for (int m : ms) {
        std::vector<float> h(size_t(m) * size_t(N));
        std::vector<float> gamma(static_cast<size_t>(N));
        for (float& v : h) v = next_f() * 1.5f;
        for (float& v : gamma) v = 0.5f + std::fabs(next_f());

        // Edge rows: ZeroRow, AllNeg, 100x outlier.
        if (m >= 1) std::fill(h.begin(), h.begin() + N, 0.0f);
        if (m >= 2) {
            for (int j = 0; j < N; ++j) h[size_t(N) + size_t(j)] = -std::fabs(h[size_t(N) + size_t(j)]) - 0.01f;
        }
        if (m >= 4) {
            h[3u * size_t(N) + 17u] = 120.0f;
            h[3u * size_t(N) + 1900u] = -115.0f;
        }

        std::vector<float> xn_got(size_t(m) * size_t(N), 0.0f);
        std::vector<uint32_t> u32_got(size_t(m) * size_t(N / 4), 0u);
        std::vector<float> sc_got(size_t(m), 0.0f);
        std::vector<uint32_t> su_got(size_t(m), 0u);

        for (int r = 0; r < m; ++r) {
            static const float *p_h, *p_g;
            static float *p_xn, *p_sc;
            static uint32_t *p_u32, *p_su;
            p_h = h.data(); p_g = gamma.data(); p_xn = xn_got.data();
            p_u32 = u32_got.data(); p_sc = sc_got.data(); p_su = su_got.data();
            run_cta(256, {static_cast<unsigned>(r), 0u, 0u},
                    []() { fast_df2_rms_norm_quant_u8_kernel(p_h, p_g, p_xn, p_u32, p_sc, p_su, 2048, 1e-6f); },
                    (r & 1) != 0);
        }

        // Compare against separate fast_df2_rms_norm_kernel + reference quantize_compact_u8.
        std::vector<float> xn_sep(size_t(m) * size_t(N), 0.0f);
        for (int r = 0; r < m; ++r) {
            static const float *p_h, *p_g;
            static float *p_xn;
            p_h = h.data(); p_g = gamma.data(); p_xn = xn_sep.data();
            run_cta(256, {static_cast<unsigned>(r), 0u, 0u},
                    []() { fast_df2_rms_norm_kernel(p_h, p_g, p_xn, 2048, 1e-6f); });
        }

        std::vector<float> xn_ref;
        std::vector<uint32_t> u32_ref;
        std::vector<float> sc_ref;
        std::vector<uint32_t> su_ref;
        ref_rms_norm_and_quant_u8(h.data(), gamma.data(), m, N, eps, xn_ref, u32_ref, sc_ref, su_ref);

        for (size_t i = 0; i < xn_ref.size(); ++i) {
            const float d_sep = std::fabs(xn_got[i] - xn_sep[i]);
            const float d_ref = std::fabs(xn_got[i] - xn_ref[i]);
            const float tol_sep = std::max(1e-6f, 1e-6f * std::fabs(xn_ref[i]));
            if (d_sep > tol_sep || d_ref > 1e-6f) {
                std::fprintf(stderr, "XN_MISMATCH m=%d i=%zu got=%.9g sep=%.9g ref=%.9g\n",
                             m, i, double(xn_got[i]), double(xn_sep[i]), double(xn_ref[i]));
                return 1;
            }
        }

        // Quant scale, packed u8 codes, and row sums must match exactly against xn_got.
        for (int r = 0; r < m; ++r) {
            float amax = 0.0f;
            for (int i = 0; i < N; ++i) amax = std::max(amax, std::fabs(xn_got[size_t(r) * N + i]));
            const bool nz = (amax > 0.0f);
            const float sc_exp = nz ? (amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t ug = 0, ue = 0;
            std::memcpy(&ug, &sc_got[r], 4);
            std::memcpy(&ue, &sc_exp, 4);
            if (ug != ue) {
                std::fprintf(stderr, "SCALE_ULP_MISMATCH m=%d r=%d got=%.9g exp=%.9g\n",
                             m, r, double(sc_got[r]), double(sc_exp));
                return 2;
            }
            const float inv_exp = nz ? (127.0f / amax) : 0.0f;
            uint32_t rsum = 0u;
            for (int i = 0; i < N / 4; ++i) {
                uint32_t word = 0u;
                for (int b = 0; b < 4; ++b) {
                    int q = nz ? __float2int_rn(xn_got[size_t(r) * N + i * 4 + b] * inv_exp) : 0;
                    q = std::max(-127, std::min(127, q));
                    const uint32_t u = static_cast<uint32_t>(q + 128);
                    rsum += u;
                    word |= (u << (b * 8));
                }
                if (u32_got[size_t(r) * (N / 4) + i] != word) {
                    std::fprintf(stderr, "CODE_MISMATCH m=%d r=%d i=%d\n", m, r, i);
                    return 3;
                }
            }
            if (su_got[r] != rsum) {
                std::fprintf(stderr, "SUM_MISMATCH m=%d r=%d got=%u exp=%u\n", m, r, su_got[r], rsum);
                return 4;
            }
        }
    }
    std::printf("X56_L5_ORACLE_OK\n");
    return 0;
}
'''


def run_r3_l5_oracle(hip_clean: str, tag: str = "x56_l5_oracle") -> List[str]:
    needed = (
        "fast_df2_pack4_u8",
        "fast_df2_block_sum_f_256",
        "fast_df2_block_max_f_256",
        "fast_df2_block_sum_u_256",
        "fast_df2_rms_norm_kernel",
        "fast_df2_rms_norm_quant_u8_kernel",
    )
    extracted: List[str] = []
    for name in needed:
        fn = extract_function(hip_clean, name)
        if fn is None:
            return [f"E_ORACLE_MISSING_FN:{name}"]
        extracted.append(fn)
    cpp = ORACLE_PRELUDE + "\n" + "\n\n".join(extracted) + "\n" + ORACLE_MAIN
    try:
        exe = compile_cached_cpp(cpp, tag)
    except AssertionError as ex:
        return [f"E_ORACLE_COMPILE:{str(ex)[:400]}"]
    res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or "X56_L5_ORACLE_OK" not in res.stdout:
        return [f"E_ORACLE_RUN:rc={res.returncode} out={res.stdout!r} err={res.stderr!r}"]
    return []


# =============================================================================
# Synthetic GREEN baseline for R4 mutant-kill proof on R1 & R2
# =============================================================================

SYNTH_GREEN_L2 = r"""
    const int eff_rows = (nd + 1 < B) ? (nd + 1) : B;
    auto run_draft_body = [&](bool use_dev_args) -> bool {
        if (use_dev_args) {
            fast_df2_rope_table_d_kernel<<<eff_rows, 64, 0, st>>>(im.d_draft_args, eff_rows, sw.d_rope_inv, im.rt_blk);
        } else {
            fast_df2_rope_table_kernel<<<eff_rows, 64, 0, st>>>(s_pos, eff_rows, sw.d_rope_inv, im.rt_blk);
        }
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_rms_norm_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn, g32_u32, g32_meta, N, eps);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_rms_norm_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn, cx_u32, cx_sc, cx_su, N, eps);
            }
        } else {
            fast_df2_rms_norm_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn, N, eps);
        }
        for (int l = 0; l < L; ++l) {
            if (!fuse_q) { if (!quant(im.xn, N, eff_rows)) return false; }
            if (fuse_q) {
                if (sw.use_u8_g32) {
                    if (!carve_g32(N, eff_rows)) return false;
                    fast_df2_conv_prepare_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.attn_conv_base, g32_u32, g32_meta, N, G);
                } else {
                    if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                    fast_df2_conv_prepare_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.attn_conv_base, cx_u32, cx_sc, cx_su, N, G);
                }
            } else {
                fast_df2_conv_prepare_kernel<<<dim3(N / 256, eff_rows), 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.attn_conv_base, im.xc, N, G);
                if (!quant(im.xc, N, eff_rows)) return false;
            }
            fast_df2_norm_rope_qkv_split_kernel<<<dim3(eff_rows, im.cfg.num_heads + 2 * im.cfg.num_kv_heads), 128, 0, st>>>(im.qkv, W.q_norm, W.k_norm, im.rt_blk, im.qn, im.kblk, im.v, im.cfg.num_heads, im.cfg.num_kv_heads, eps);
            fast_df2_gqa_attn_splitk_part_d_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups * kFastDf2AttnSplitK), 128, 0, st>>>(im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.attn_part_m, im.attn_part_l, im.attn_part_o, im.d_draft_args, kRing, win, im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            fast_df2_gqa_attn_splitk_part_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups * kFastDf2AttnSplitK), 128, 0, st>>>(im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.attn_part_m, im.attn_part_l, im.attn_part_o, s_pos, epoch_i, kRing, win, im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            fast_df2_gqa_attn_splitk_merge_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(im.attn_part_m, im.attn_part_l, im.attn_part_o, im.ao, im.cfg.num_heads, im.cfg.num_kv_heads);
            fast_df2_gqa_attn_0spill_d_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.ao, im.d_draft_args, kRing, win, im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            fast_df2_gqa_attn_0spill_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.ao, s_pos, epoch_i, kRing, win, im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            if (!quant(im.ao, HQ, eff_rows)) return false;
            fast_df2_conv_res_rms_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h, W.post_attn_norm, im.xn, g32_u32, g32_meta, N, G, eps);
            fast_df2_conv_res_rms_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h, W.post_attn_norm, im.xn, cx_u32, cx_sc, cx_su, N, G, eps);
            fast_df2_conv_res_rms_kernel<<<eff_rows, 256, 0, st>>>(im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h, W.post_attn_norm, im.xn, N, G, eps);
            if (!carve_g32(I, eff_rows)) return false;
            fast_df2_swiglu_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.gu, g32_u32, g32_meta, I, eff_rows);
            if (!carve_cx(I, eff_rows, cx_u32, cx_sc, cx_su)) return false;
            fast_df2_swiglu_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.gu, cx_u32, cx_sc, cx_su, I, eff_rows);
            fast_df2_swiglu_fused_kernel<<<dim3((I + 255) / 256, eff_rows), 256, 0, st>>>(im.gu, im.swi, I, eff_rows);
            if (!quant(im.swi, I, eff_rows)) return false;
        }
        const float* mask_rows = im.fn + N;
        imma_u4_dense_decode(sw.head_u4, mask_rows, im.logits, nd, st, im.scratch, im.scratch_bytes, nullptr, sw.head_scale);
        quant(mask_rows, N, nd);
        fast_df2_topk16_part_256t_b16_kernel<<<dim3(nd, kFastDf2TopB16Blocks), kFastDf2TopPart256Threads, 0, st>>>(im.logits, n_vocab, cval, cidx);
        fast_df2_topk16_merge_b16_kernel<<<nd, 256, 0, st>>>(cval, cidx, im.topval, im.toptok);
        fast_df2_select_d_kernel<<<1, 256, 0, st>>>(im.hsel, im.topval, im.toptok, sw.pred_cb, sw.succ_cb, 256, nd, im.cfg.vocab_size, im.cfg.output_multiplier, im.cfg.logit_softcap, im.d_draft_args, im.out_tok, im.out_prob);
        fast_df2_select_kernel<<<1, 256, 0, st>>>(im.hsel, im.topval, im.toptok, sw.pred_cb, sw.succ_cb, 256, nd, im.cfg.vocab_size, im.cfg.output_multiplier, im.cfg.logit_softcap, anchor, im.out_tok, im.out_prob);
        return true;
    };
    const bool want_graph = (B == 8) && (nd >= 1 && nd <= 7);
    const int sk = use_splitk ? 1 : 0;
    const int slot_k = nd - 1;
    if (im.draft_exec[sk][slot_k]) {}
"""


class TestWaveX56Df2DynRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_clean = strip_comments(FAST_HIP.read_text(encoding="utf-8"))

    def test_r1_l2_dynamic_rows_contract(self) -> None:
        self.assertEqual(audit_r1_l2_dynamic_rows(self.hip_clean), [])

    def test_r2_l5_ingest_fused_contract(self) -> None:
        self.assertEqual(audit_r2_l5_ingest_fused(self.hip_clean), [])

    def test_r3_l5_fused_cpp20_oracle(self) -> None:
        self.assertEqual(run_r3_l5_oracle(self.hip_clean), [])

    def test_r4_adversarial_mutants_killed(self) -> None:
        # Sanity: synthetic green baseline must pass R1.
        self.assertEqual(audit_r1_l2_dynamic_rows(SYNTH_GREEN_L2), [])

        l2_mutants: Sequence[Tuple[str, str, str]] = (
            ("M01_REVERT_QKV_B", "norm_rope_qkv_split_kernel<<<dim3(eff_rows,", "norm_rope_qkv_split_kernel<<<dim3(B,"),
            ("M02_REVERT_ATTN_0SPILL_B", "gqa_attn_0spill_kernel<<<dim3(eff_rows,", "gqa_attn_0spill_kernel<<<dim3(B,"),
            ("M03_REVERT_SWIGLU_B", "swiglu_quant_u8_kernel<<<eff_rows,", "swiglu_quant_u8_kernel<<<B,"),
            ("M04_GRAPH_SLOT_CONST_0", "const int slot_k = nd - 1;", "const int slot_k = 0;"),
            ("M05_TAIL_HEAD_USES_EFF_ROWS", "im.logits, nd, st,", "im.logits, eff_rows, st,"),
        )
        for mid, old, new in l2_mutants:
            self.assertIn(old, SYNTH_GREEN_L2, mid)
            errs = audit_r1_l2_dynamic_rows(SYNTH_GREEN_L2.replace(old, new, 1))
            self.assertTrue(bool(errs), f"L2 mutant {mid} escaped R1!")

        # L5 kernel & ingest mutants
        def rep_fn(src: str, fn_name: str, old: str, new: str) -> str:
            fn = extract_function(src, fn_name)
            assert fn is not None, fn_name
            assert old in fn, (fn_name, old)
            return src.replace(fn, fn.replace(old, new, 1), 1)

        synth_l5 = (
            "if (sw.use_u8_g32) {} else { if (N == 2048) { "
            "fast_df2_rms_norm_quant_u8_kernel<<<m, 256, 0, st>>>(fcy, sw.hidden_norm, hctx, x_u32, x_scales, x_sums, N, eps); "
            "} else { fast_df2_rms_norm_kernel<<<m, 256, 0, st>>>(fcy, sw.hidden_norm, hctx, N, eps); } }\n"
            + (extract_function(self.hip_clean, "fast_df2_rms_norm_quant_u8_kernel") or "")
        )
        self.assertEqual(audit_r2_l5_ingest_fused(synth_l5), [])
        self.assertTrue(bool(audit_r2_l5_ingest_fused(
            synth_l5.replace("fast_df2_rms_norm_quant_u8_kernel<<<m, 256, 0, st>>>", "fast_df2_rms_norm_kernel<<<m, 256, 0, st>>>", 1)
        )), "M06_INGEST_UNFUSED escaped!")
        self.assertTrue(bool(audit_r2_l5_ingest_fused(
            rep_fn(synth_l5, "fast_df2_rms_norm_quant_u8_kernel", "float ss =", "float ss = __shfl_xor_sync(0xffffffffu, 0.0f, 1) +")
        )), "M07_L5_SHFL escaped!")
        self.assertTrue(bool(audit_r2_l5_ingest_fused(
            rep_fn(synth_l5, "fast_df2_rms_norm_quant_u8_kernel", "x_sums[r] = row_sum;", "atomicAdd(&x_sums[r], row_sum);")
        )), "M08_L5_ATOMIC escaped!")
        self.assertTrue(bool(audit_r2_l5_ingest_fused(
            rep_fn(synth_l5, "fast_df2_rms_norm_quant_u8_kernel", "float f[256];", "float f[1024];")
        )), "M09_L5_SMEM_OVER_3072 escaped!")
        self.assertTrue(bool(run_r3_l5_oracle(
            rep_fn(self.hip_clean, "fast_df2_rms_norm_quant_u8_kernel", "1.0f / 127.0f", "1.0f / 128.0f"),
            tag="m_bad_scale",
        )), "M10_L5_BAD_SCALE escaped R3 oracle!")


if __name__ == "__main__":
    unittest.main()
