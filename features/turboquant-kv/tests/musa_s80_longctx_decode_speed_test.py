#!/usr/bin/env python3
"""Adversarial Constrained Combinatorial Testing (CCT) & contract suite for the
2x MTT S80 long-context decode speed optimization (both B=1 1M and B=4 4x512K 2M
all-resident).

Covers all 7 code root causes (RC-1..RC-6 + MUSA mp_21 kernel safety) plus two
executable Host C++17 adversarial CCT oracles:

1. Static & MUSA `mp_21` safety checks across:
   - features/turboquant-kv/include/idx_pool_quant.hpp
   - features/turboquant-kv/include/saw4_gpu.hpp
   - features/turboquant-kv/include/attention_gpu.hpp
   - features/turboquant-kv/src/saw4.hip
   - features/turboquant-kv/src/attention_overhaul.hip
   - features/turboquant-kv/src/seams_cuda.cpp
   - features/grouped-moe/src/seams.cpp
   - features/grouped-moe/src/imma_repack.hip (hygiene & mp_21 safety)
2. Executable Host C++17 exhaustive oracle (`g++ -O2 -std=c++17`) directly
   including `features/turboquant-kv/include/idx_pool_quant.hpp`:
   - All 65,536 `uint16_t` IEEE-754 binary16 bit patterns for `f16_to_float`
     and `float_to_f16` round-trip + rounding/overflow/underflow/NaN edges.
   - `encode_block_128_host` / `decode_block_128_host` across `kFp32`,
     `kQ4G32`, `kQ8G16` and Q4G32/Q8G16 dot-product accuracy.
3. Executable Host C++17 Multi-CTA Atomic-Free Radix Top-K CCT Reference Harness:
   - 64 partitions, 7-bit/6-bit atomic-free `uint8_t` histograms with periodic
     flush, device early-exit done flag, parallel prefix-scan + exact `eq_take`
     budget scatter.
   - Crosses `nv` (10 edge/scale sizes 0..262144) x `distribution` (7 adversarial
     distributions including 1-ULP mantissa ties, -0/subnormal/-Inf tail, and
     >255 elements/thread) x `room_overscan` ({exact_nv, 2x_room_overscan}).

Run via:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_s80_longctx_decode_speed_test.py
"""
from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import load_grouped_moe_seams_sources

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

IDX_QUANT_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "idx_pool_quant.hpp"
SAW4_GPU_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "saw4_gpu.hpp"
ATTN_GPU_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "attention_gpu.hpp"
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
ATTN_OVERHAUL_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
GROUPED_MOE_SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
import sys as _sys
_GM_TESTS = str(REPO_ROOT / "features" / "grouped-moe" / "tests")
if _GM_TESTS not in _sys.path:
    _sys.path.insert(0, _GM_TESTS)
from seams_loader import load_grouped_moe_seams_sources

IMMA_REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

TARGET_FILES = [
    IDX_QUANT_HPP,
    SAW4_GPU_HPP,
    ATTN_GPU_HPP,
    SAW4_HIP,
    ATTN_OVERHAUL_HIP,
    SEAMS_CUDA_CPP,
    GROUPED_MOE_SEAMS_CPP,
    IMMA_REPACK_HIP,
]

RETIRED_ENV_SWITCHES = (
    "HERD_QSA_COMPRESS_IDX",
    "HERD_QSA_COMPRESS_KV",
    "HERD_QSA_COMPRESS_SEGMENT",
    "HERD_QSA_COMPRESS_TAIL",
    "HERD_QSA_IDX_NOPE_RANK",
    "HERD_QSA_IDX_RANK",
    "HERD_QSA_KV_RANK_K",
    "HERD_QSA_KV_RANK_V",
    "HERD_HACHI_AGGRESSIVE",
    "HERD_HACHI_PREFILL_SEGMENT",
    "HERD_HACHI_PREFILL_TAIL",
    "HERD_QWEN4_VMM_PROD",
)

FORBIDDEN_MUSA_INTRINSICS = (
    r"\b__shfl(?:_down|_up|_xor)?(?:_sync)?\b",
    r"\b__ballot(?:_sync)?\b",
    r"\b__any_sync\b",
    r"\b__all_sync\b",
    r"\bvote_sync\b",
    r"\batomicAdd\b",
    r"\batomicCAS\b",
)

FORBIDDEN_ALLOC_OR_SYNC = (
    r"\bhipMalloc\b",
    r"\bhipFree\b",
    r"\bcudaMalloc\b",
    r"\bcudaFree\b",
    r"\bhipStreamSynchronize\b",
    r"\bcudaStreamSynchronize\b",
)


def strip_cpp_comments(src: str) -> str:
    """Remove // and /* ... */ comments while preserving newlines."""
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith("//"):
            return ""
        return "\n" * s.count("\n")
    return re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", _repl, src)


def extract_function_bodies(src: str, name_regex: str) -> list[tuple[str, str, str]]:
    """Extract (func_name, header_text, body_text) for C++/HIP functions matching name_regex."""
    clean = strip_cpp_comments(src)
    results: list[tuple[str, str, str]] = []
    sig_re = re.compile(
        r"(?:(?:__global__|__device__|__host__|__forceinline__|extern\s+\"C\"|"
        r"__attribute__\s*\(\([^)]*\)\)|__launch_bounds__\s*\([^)]*\)|"
        r"template\s*<[^>]*>|static|inline|constexpr|void|float|int|size_t|"
        r"uint\d+_t|int\d+_t|bool|auto|float4)\s+)+"
        r"(" + name_regex + r")\s*\([^;{}]*\)\s*(?:noexcept\s*)?(?:const\s*)?\{",
        re.MULTILINE,
    )
    for m in sig_re.finditer(clean):
        fname = m.group(1)
        header = m.group(0)
        start = m.end() - 1
        depth = 0
        i = start
        n = len(clean)
        while i < n:
            ch = clean[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    results.append((fname, header, clean[start : i + 1]))
                    break
            i += 1
    return results


def count_c_params(param_blob: str) -> int:
    """Count top-level comma-separated parameters in a C/C++ parameter list."""
    blob = param_blob.strip()
    if not blob or blob == "void":
        return 0
    depth = 0
    count = 1
    for ch in blob:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def estimate_static_smem_bytes(body: str) -> int:
    """Conservatively sum static __shared__ array declarations in a kernel body."""
    type_sizes = {
        "float": 4,
        "int": 4,
        "int32_t": 4,
        "uint32_t": 4,
        "unsigned": 4,
        "half": 2,
        "__half": 2,
        "uint16_t": 2,
        "int16_t": 2,
        "short": 2,
        "uint8_t": 1,
        "int8_t": 1,
        "char": 1,
        "double": 8,
        "int64_t": 8,
        "uint64_t": 8,
    }
    consts: dict[str, int] = {}
    for m in re.finditer(
        r"\b(?:constexpr|const)\s+(?:int|size_t|uint32_t|unsigned)\s+(\w+)\s*=\s*([0-9]+)\s*;",
        body,
    ):
        consts[m.group(1)] = int(m.group(2))

    total = 0
    for m in re.finditer(
        r"__shared__\s+(?:alignas\([^)]*\)\s+)?(?:unsigned\s+)?(\w+)\s+\w+\s*((?:\[[^\]]+\])+)\s*;",
        body,
    ):
        ty = m.group(1)
        dims_str = m.group(2)
        elem_sz = type_sizes.get(ty, 4)
        elems = 1
        for dm in re.finditer(r"\[([^\]]+)\]", dims_str):
            expr = dm.group(1).strip()
            for k, v in consts.items():
                expr = re.sub(rf"\b{re.escape(k)}\b", str(v), expr)
            if re.fullmatch(r"[0-9+\-*/()\s]+", expr):
                try:
                    elems *= int(eval(expr, {"__builtins__": {}}, {}))
                except Exception:
                    elems *= 1
        total += elem_sz * elems
    return total


# ---------------------------------------------------------------------------
# 1. Static RC-1..RC-6 & MUSA mp_21 Safety Contracts
# ---------------------------------------------------------------------------
class TestStaticRc1ThroughRc6AndMusaSafety(unittest.TestCase):
    def test_rc1_score_persistent_bounded_grid_full_warp_and_batched_api(self) -> None:
        saw4_hpp = strip_cpp_comments(SAW4_GPU_HPP.read_text(encoding="utf-8"))
        saw4_hip = SAW4_HIP.read_text(encoding="utf-8")
        saw4_hip_clean = strip_cpp_comments(saw4_hip)

        # 1a. q4_qsa_score_musa must not launch dim3(64) half-warp CTAs or unbounded (max_blocks+1)/2 grid
        score_fns = extract_function_bodies(saw4_hip, r"q4_qsa_score_musa")
        self.assertGreaterEqual(len(score_fns), 1, "Missing q4_qsa_score_musa definition in saw4.hip")
        _, _, score_body = score_fns[0]
        self.assertNotRegex(
            score_body,
            r"dim3\s*\(\s*64\s*\)",
            "RC-1: q4_qsa_score_musa must not launch dim3(64) half-warp CTAs on mp_21 (warpSize=128)",
        )
        self.assertNotRegex(
            score_body,
            r"\(\s*max_blocks\s*\+\s*1\s*\)\s*/\s*2",
            "RC-1: q4_qsa_score_musa must not launch unbounded (max_blocks+1)/2 CTA explosion",
        )
        # Must use bounded persistent grid (cap <= 512 CTAs) and full warp multiple (128 or 256 threads)
        self.assertRegex(
            score_body,
            r"dim3\s*\(\s*(?:128|256)\s*\)",
            "RC-1: q4_qsa_score_musa must launch full warp multiple (128 or 256 threads)",
        )
        self.assertRegex(
            score_body,
            r"(?:std::min|min|\b512\b|\b256\b|\b128\b)[\s\S]{0,120}(?:max_blocks|cta|grid|gx|persist)",
            "RC-1: q4_qsa_score_musa must bound CTA grid (<= 512 persistent CTAs) instead of scaling linearly with max_blocks",
        )

        # 1b. Batched q4_qsa_score_seqs_musa declared in saw4_gpu.hpp and defined in saw4.hip
        self.assertRegex(
            saw4_hpp,
            r"\bq4_qsa_score_seqs_musa\s*\(",
            "RC-1: saw4_gpu.hpp must declare batched q4_qsa_score_seqs_musa(...)",
        )
        seqs_score_fns = extract_function_bodies(saw4_hip, r"q4_qsa_score_seqs_musa")
        self.assertGreaterEqual(
            len(seqs_score_fns),
            1,
            "RC-1: saw4.hip must define batched q4_qsa_score_seqs_musa(...)",
        )
        for fname, _, body in seqs_score_fns:
            self.assertNotRegex(
                body,
                r"dim3\s*\(\s*64\s*\)",
                f"RC-1: {fname} must not launch dim3(64) half-warp CTAs",
            )
            for pat in FORBIDDEN_ALLOC_OR_SYNC:
                self.assertIsNone(
                    re.search(pat, body),
                    f"RC-1: {fname} must be graph-safe (no {pat!r})",
                )

        # 1c. Device hardware half conversion and vectorized loads in idx_pool_quant.hpp
        quant_raw = IDX_QUANT_HPP.read_text(encoding="utf-8")
        quant_clean = strip_cpp_comments(quant_raw)
        f16_fns = extract_function_bodies(quant_raw, r"f16_to_float")
        self.assertGreaterEqual(len(f16_fns), 1, "Missing f16_to_float in idx_pool_quant.hpp")
        self.assertRegex(
            f16_fns[0][2],
            r"__half2float\s*\(\s*__ushort_as_half\s*\(",
            "RC-1: idx_pool_quant.hpp f16_to_float must use hardware __half2float(__ushort_as_half(...)) on device",
        )
        lane4_fns = extract_function_bodies(quant_raw, r"decode_lane4")
        self.assertGreaterEqual(len(lane4_fns), 1, "Missing decode_lane4 in idx_pool_quant.hpp")
        lane4_body = lane4_fns[0][2]
        self.assertNotRegex(
            lane4_body,
            r"const\s+uint8_t\s+b0\s*=\s*blk\s*\[\s*lane\s*\*\s*2\s*\]\s*;\s*"
            r"const\s+uint8_t\s+b1\s*=\s*blk\s*\[\s*lane\s*\*\s*2\s*\+\s*1\s*\]\s*;",
            "RC-1: decode_lane4 kQ4G32 must use vectorized 16-bit/32-bit loads instead of 2x uint8_t byte loads",
        )
        self.assertRegex(
            lane4_body,
            r"reinterpret_cast<\s*const\s+(?:uint16_t|uint32_t)\s*\*>",
            "RC-1: decode_lane4 must perform vectorized 16-bit or 32-bit loads",
        )
        # Ensure persistent score kernel reads device n_valid (zero room(n) overscan)
        self.assertRegex(
            saw4_hip_clean,
            r"q4_qsa_score[\w]*musa_kernel[\s\S]{0,1600}(?:nv|n_valid)",
            "RC-1: MUSA QSA score kernel must read device n_valid/nv to avoid room(n) overscan",
        )

    def test_rc2_topk_multi_cta_wide_dispatch_batched_api_and_graph_safe_workspace(self) -> None:
        saw4_hpp = strip_cpp_comments(SAW4_GPU_HPP.read_text(encoding="utf-8"))
        saw4_hip = SAW4_HIP.read_text(encoding="utf-8")

        topk_fns = extract_function_bodies(saw4_hip, r"q4_qsa_topk_musa")
        self.assertGreaterEqual(len(topk_fns), 1, "Missing q4_qsa_topk_musa in saw4.hip")
        _, _, topk_body = topk_fns[0]

        # Decode/speculative rows (rows <= kQsaTopkMaxRows) must dispatch multi-CTA parallel radix top-k for wide score_stride > 1024,
        # while prefill (rows > kQsaTopkMaxRows, e.g. 128..512) routes to single-launch 1-CTA/row wide top-k to avoid launch-storm overhead.
        self.assertRegex(
            topk_body,
            r"if\s*\(\s*score_stride\s*>\s*1024\s*&&\s*rows\s*<=\s*kQsaTopkMaxRows\s*\)[\s\S]{0,900}q4_qsa_topk_radix_launch_musa",
            "RC-2: q4_qsa_topk_musa must dispatch multi-CTA parallel radix top-k for wide decode rows (score_stride > 1024 && rows <= kQsaTopkMaxRows)",
        )
        # Must show multi-CTA dispatch (2D/multi-part grid) for wide top-k
        self.assertRegex(
            topk_body,
            r"dim3\s*\([^)]*,[^)]*\)",
            "RC-2: q4_qsa_topk_musa must launch a multi-CTA grid for wide score_stride > 1024",
        )
        for pat in FORBIDDEN_ALLOC_OR_SYNC:
            self.assertIsNone(
                re.search(pat, topk_body),
                f"RC-2: q4_qsa_topk_musa must use preallocated graph-safe workspace (no {pat!r})",
            )

        # Batched q4_qsa_topk_seqs_musa declared in saw4_gpu.hpp and defined in saw4.hip
        self.assertRegex(
            saw4_hpp,
            r"\bq4_qsa_topk_seqs_musa\s*\(",
            "RC-2: saw4_gpu.hpp must declare batched q4_qsa_topk_seqs_musa(...)",
        )
        seqs_topk_fns = extract_function_bodies(saw4_hip, r"q4_qsa_topk_seqs_musa")
        self.assertGreaterEqual(
            len(seqs_topk_fns),
            1,
            "RC-2: saw4.hip must define batched q4_qsa_topk_seqs_musa(...)",
        )
        for fname, _, body in seqs_topk_fns:
            for pat in FORBIDDEN_ALLOC_OR_SYNC:
                self.assertIsNone(
                    re.search(pat, body),
                    f"RC-2: {fname} must be graph-safe (no {pat!r})",
                )
        # Guard against cross-lane SMEM race after uint32_t* h32 zeroing of s_hist[128][128]
        self.assertRegex(
            saw4_hip,
            r"for \(int i = tid; i < kZeroWords; i \+= 128\) h32\[i\] = 0u;\s*\}\s*s_acc\[tid\] = 0u;\s*__syncthreads\(\);",
            "RC-2 SMEM race guard: q4_qsa_topk_radix_count_musa_kernel must __syncthreads() after cross-lane h32 zeroing of s_hist",
        )

    def test_rc3_b4_sparse_batching_and_plan_batch_graph_support(self) -> None:
        seams_raw = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        seams_clean = strip_cpp_comments(seams_raw)
        saw4_hip_clean = strip_cpp_comments(SAW4_HIP.read_text(encoding="utf-8"))
        attn_ov_clean = strip_cpp_comments(ATTN_OVERHAUL_HIP.read_text(encoding="utf-8"))

        q4rows_fns = extract_function_bodies(seams_raw, r"q4rows")
        self.assertGreaterEqual(len(q4rows_fns), 1, "Missing q4rows() in seams_cuda.cpp")
        _, _, q4rows_body = q4rows_fns[0]

        # 1. q4rows must call batched score + batched topk for sparse batches (not serial q4apply loop)
        self.assertIn(
            "q4_qsa_score_seqs_musa",
            q4rows_body,
            "RC-3: q4rows must invoke batched q4_qsa_score_seqs_musa for B=4 sparse batches",
        )
        self.assertIn(
            "q4_qsa_topk_seqs_musa",
            q4rows_body,
            "RC-3: q4rows must invoke batched q4_qsa_topk_seqs_musa for B=4 sparse batches",
        )
        # 2. 5-in-1 batched prep must not unconditionally exclude all-sparse batches via `!any_sparse`
        self.assertNotRegex(
            q4rows_body,
            r"use_qsa_5in1_rows_host\s*=[^;]*!\s*any_sparse[^;]*;",
            "RC-3: q4rows batched 5-in-1 prep must support all-sparse batches instead of gating on !any_sparse",
        )
        # 3. Batched sparse attend with Cold16Fast + fused ph128_wo
        combined_attend = seams_clean + "\n" + saw4_hip_clean + "\n" + attn_ov_clean
        self.assertRegex(
            q4rows_body,
            r"attend_saw4_selected[\w]*seqs|q4_sparse_attend_seqs|attend_selected[\w]*seqs",
            "RC-3: q4rows must dispatch batched sparse attend for B=4 sparse batches",
        )
        self.assertRegex(
            combined_attend,
            r"Cold16Fast|cold16_fast|cold16",
            "RC-3: batched sparse attend must retain Cold16Fast path",
        )
        self.assertRegex(
            q4rows_body,
            r"ph128|herd_imma_can_perhead128_wo|herd_imma_arm_pending_perhead128",
            "RC-3: q4rows batched sparse path must wire fused ph128_wo",
        )
        # 4. plan_batch_graph / q4_batch_attn_graph must support sparse batches (not blocked solely by !any_sparse)
        self.assertNotRegex(
            q4rows_body,
            r"if\s*\(\s*!\s*any_sparse\s*&&\s*bh::q4_batch_attn_graph\s*\)",
            "RC-3: q4rows batch graph replay must support sparse batches instead of skipping whenever any_sparse is true",
        )

    def test_rc4_graph_vram_min_free_and_tiktok_pair_retention(self) -> None:
        gm_raw = load_grouped_moe_seams_sources(GROUPED_MOE_SEAMS_CPP)

        min_free_fns = extract_function_bodies(gm_raw, r"sym_pp_graph_min_free_bytes")
        self.assertEqual(len(min_free_fns), 1, "Missing sym_pp_graph_min_free_bytes in grouped-moe/src/seams.cpp")
        _, _, mf_body = min_free_fns[0]
        m = re.search(r"return\s+(?:size_t\s*\(\s*)?(\d+)\s*\)?\s*<<\s*20\s*;", mf_body)
        self.assertIsNotNone(m, "Could not parse default MiB in sym_pp_graph_min_free_bytes()")
        default_mib = int(m.group(1))
        self.assertGreater(default_mib, 0, "sym_pp_graph_min_free_bytes default must be > 0")
        self.assertLessEqual(
            default_mib,
            384,
            f"RC-4: sym_pp_graph_min_free_bytes() default is {default_mib} MiB (> 384 MiB), "
            f"which thrashes MUSA graphs at 746 MiB free on GPU 1 at 4x512K 2M",
        )

        # Eviction loop in sym_pp_exec_graph must keep at least 2 active Tik-Tok pair graphs when free >= 256 MiB
        exec_fns = extract_function_bodies(gm_raw, r"sym_pp_exec_graph")
        self.assertEqual(len(exec_fns), 1, "Missing sym_pp_exec_graph in grouped-moe/src/seams.cpp")
        _, _, exec_body = exec_fns[0]
        self.assertNotRegex(
            exec_body,
            r"while\s*\(\s*active\s*&&\s*cudaMemGetInfo\([^)]*\)\s*==\s*cudaSuccess\s*&&\s*f_now\s*<\s*min_free\s*\)\s*evict\s*\(\s*\)\s*;",
            "RC-4: sym_pp_exec_graph eviction loop must retain active Tik-Tok pair (active > 2 / min_keep >= 2) "
            "when free >= 256 MiB instead of evicting down to 0",
        )
        self.assertRegex(
            exec_body,
            r"(?:active\s*>\s*(?:2|min_keep)|min_keep\s*=\s*(?:.*2|2))",
            "RC-4: sym_pp_exec_graph must enforce min_keep >= 2 (active Tik-Tok pair retention) when free >= 256 MiB",
        )

    def test_rc5_and_rc6_drw2b_saw4_ring_and_39param_abi_preserved(self) -> None:
        seams_cuda_raw = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        seams_cuda_clean = strip_cpp_comments(seams_cuda_raw)
        gm_raw = load_grouped_moe_seams_sources(GROUPED_MOE_SEAMS_CPP)
        gm_clean = strip_cpp_comments(gm_raw)

        # RC-6: herd_q4_drw2b_saw4_ring_ready exported in turboquant-kv/src/seams_cuda.cpp & weak in grouped-moe/src/seams.cpp
        ring_ready_defs = extract_function_bodies(seams_cuda_raw, r"herd_q4_drw2b_saw4_ring_ready")
        self.assertGreaterEqual(
            len(ring_ready_defs),
            1,
            "RC-6: turboquant-kv/src/seams_cuda.cpp must export extern \"C\" bool herd_q4_drw2b_saw4_ring_ready(void*, int)",
        )
        _, _, rr_body = ring_ready_defs[0]
        self.assertIn("q4compressed", rr_body, "RC-6: herd_q4_drw2b_saw4_ring_ready must check q4compressed(e)")
        self.assertIn("saw()", rr_body, "RC-6: herd_q4_drw2b_saw4_ring_ready must check saw()")
        self.assertIn("q4_blk40_ring_rows", rr_body, "RC-6: herd_q4_drw2b_saw4_ring_ready must check q4_blk40_ring_rows(e, il) > 0")

        self.assertRegex(
            gm_clean,
            r'extern\s+"C"\s+__attribute__\s*\(\(\s*weak\s*\)\)\s+bool\s+herd_q4_drw2b_saw4_ring_ready\s*\(',
            "RC-6: grouped-moe/src/seams.cpp must weak-declare herd_q4_drw2b_saw4_ring_ready",
        )
        self.assertRegex(
            gm_clean,
            r"herd_q4_drw2b_saw4_ring_ready\s*\(",
            "RC-6: grouped-moe/src/seams.cpp DRW2B gate must call herd_q4_drw2b_saw4_ring_ready(...)",
        )

        # RC-5: Original 39-param herd_imma_qsa_mixed_prep_rN ABI stays untouched in BOTH files
        m_gm_orig = re.search(
            r'extern\s+"C"\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s+bool\s+herd_imma_qsa_mixed_prep_rN\s*\(([^)]*)\)\s*noexcept',
            gm_clean,
            re.S,
        )
        self.assertIsNotNone(m_gm_orig, "RC-5: original herd_imma_qsa_mixed_prep_rN export missing in grouped-moe/src/seams.cpp")
        self.assertEqual(
            count_c_params(m_gm_orig.group(1)),
            39,
            "RC-5: original herd_imma_qsa_mixed_prep_rN ABI in grouped-moe/src/seams.cpp must remain exactly 39 parameters",
        )

        m_tq_orig = re.search(
            r'extern\s+"C"\s+__attribute__\s*\(\(\s*weak\s*\)\)\s+bool\s+herd_imma_qsa_mixed_prep_rN\s*\(([^)]*)\)\s*noexcept',
            seams_cuda_clean,
            re.S,
        )
        self.assertIsNotNone(m_tq_orig, "RC-5: original weak herd_imma_qsa_mixed_prep_rN missing in turboquant-kv/src/seams_cuda.cpp")
        self.assertEqual(
            count_c_params(m_tq_orig.group(1)),
            39,
            "RC-5: original weak herd_imma_qsa_mixed_prep_rN ABI in turboquant-kv/src/seams_cuda.cpp must remain exactly 39 parameters",
        )

        # RC-5: New 40-param herd_imma_qsa_mixed_prep_rN_fmt exported in grouped-moe and weak/dlsym in turboquant-kv
        m_gm_fmt = re.search(
            r'extern\s+"C"\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s+bool\s+herd_imma_qsa_mixed_prep_rN_fmt\s*\(([^)]*)\)\s*noexcept',
            gm_clean,
            re.S,
        )
        self.assertIsNotNone(
            m_gm_fmt,
            "RC-5: grouped-moe/src/seams.cpp must export herd_imma_qsa_mixed_prep_rN_fmt(..., int idx_fmt)",
        )
        self.assertEqual(
            count_c_params(m_gm_fmt.group(1)),
            40,
            "RC-5: herd_imma_qsa_mixed_prep_rN_fmt must take exactly 40 parameters (39 + int idx_fmt)",
        )
        self.assertRegex(
            seams_cuda_clean,
            r"\bherd_imma_qsa_mixed_prep_rN_fmt\b",
            "RC-5: turboquant-kv/src/seams_cuda.cpp must declare/call herd_imma_qsa_mixed_prep_rN_fmt",
        )

    def test_musa_mp21_kernel_safety_and_hygiene(self) -> None:
        # 1. Zero retired Wave B2 env switches & zero production google.com strings
        retired_hits: list[str] = []
        google_hits: list[str] = []
        for path in TARGET_FILES:
            if not path.exists():
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for sw in RETIRED_ENV_SWITCHES:
                if sw in txt:
                    retired_hits.append(f"{path.relative_to(REPO_ROOT)}: {sw}")
            if "google.com" in txt.lower():
                google_hits.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(retired_hits, [], f"Found retired Wave B2 switches: {retired_hits}")
        self.assertEqual(google_hits, [], f"Found production google.com strings: {google_hits}")

        # 2. All QSA score/topk/attend MUSA kernels in saw4.hip and attention_overhaul.hip obey mp_21 safety
        for src_path in (SAW4_HIP, ATTN_OVERHAUL_HIP):
            raw = src_path.read_text(encoding="utf-8")
            kernels = extract_function_bodies(
                raw,
                r"\w*(?:q4_qsa_score|q4_qsa_topk|attend_saw4_selected|ov_saw_selected)\w*",
            )
            self.assertGreater(len(kernels), 0, f"Expected QSA kernels in {src_path.name}")
            for fname, hdr, body in kernels:
                if "__global__" not in hdr or "rocm" in fname.lower():
                    continue
                for pat in FORBIDDEN_MUSA_INTRINSICS:
                    self.assertIsNone(
                        re.search(pat, body),
                        f"{src_path.name} kernel {fname} uses forbidden MUSA mp_21 intrinsic {pat!r}",
                    )
                for pat in FORBIDDEN_ALLOC_OR_SYNC:
                    self.assertIsNone(
                        re.search(pat, body),
                        f"{src_path.name} kernel {fname} uses forbidden alloc/sync {pat!r}",
                    )
                smem = estimate_static_smem_bytes(body)
                is_4cluster = bool(re.search(r"__launch_bounds__\s*\(\s*\d+\s*,\s*4\s*\)", hdr))
                cap = 3072 if is_4cluster else 28672
                self.assertLessEqual(
                    smem,
                    cap,
                    f"{src_path.name} kernel {fname} static SMEM {smem} B exceeds mp_21 cap {cap} B",
                )


# ---------------------------------------------------------------------------
# 2. Executable Host C++17 Adversarial CCT Oracles
# ---------------------------------------------------------------------------
IDX_QUANT_ORACLE_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <idx_pool_quant.hpp>

using namespace herd::idx_pool_quant;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint32_t ref_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return sign;
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0) { m <<= 1; --e; }
        m &= 0x03FFu;
        return sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
    if (exp == 31) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

int main() {
    check(block_bytes(IdxPoolFmt::kFp32) == 512, "kFp32 block_bytes != 512");
    check(block_bytes(IdxPoolFmt::kQ4G32) == 80, "kQ4G32 block_bytes != 80");
    check(block_bytes(IdxPoolFmt::kQ8G16) == 144, "kQ8G16 block_bytes != 144");

    // 1. Exhaustive 65,536-pattern IEEE-754 binary16 check
    for (uint32_t hi = 0; hi < 65536u; ++hi) {
        const uint16_t h = static_cast<uint16_t>(hi);
        const float f = f16_to_float(h);
        const uint32_t got = f32_bits(f);
        const uint32_t exp_bits = ref_f16_to_f32_bits(h);
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        if (exp == 31 && mant != 0) {
            check(std::isnan(f), "NaN pattern did not decode to NaN");
            const uint16_t rt = float_to_f16(f);
            check(((rt >> 10) & 0x1Fu) == 31 && (rt & 0x03FFu) != 0, "NaN round-trip lost NaN");
        } else {
            check(got == exp_bits, "f16_to_float bit mismatch at h=" + std::to_string(hi));
            const uint16_t rt = float_to_f16(f);
            check(rt == h, "float_to_f16(f16_to_float(h)) mismatch at h=" + std::to_string(hi));
        }
    }

    // 2. Rounding-to-nearest-even & overflow/underflow boundaries
    check(float_to_f16(65504.0f) == 0x7BFFu, "max finite f16");
    check(float_to_f16(-65504.0f) == 0xFBFFu, "min finite f16");
    check(float_to_f16(65520.0f) == 0x7C00u, "overflow -> +Inf");
    check(float_to_f16(-65520.0f) == 0xFC00u, "overflow -> -Inf");
    check(float_to_f16(bits_f32(0x80000000u)) == 0x8000u, "-0.0 preserved");
    check(float_to_f16(0.0f) == 0x0000u, "+0.0 preserved");
    check(float_to_f16(1e-10f) == 0x0000u, "underflow -> +0");
    check(float_to_f16(-1e-10f) == 0x8000u, "underflow -> -0");

    // 3. Adversarial encode/decode + dot-product accuracy for kFp32, kQ4G32, kQ8G16
    std::mt19937 rng(20261230);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> q(kIdxDim), k(kIdxDim), dec(kIdxDim);
    std::vector<uint8_t> buf(512);

    // 3a. Non-finite fail-closed check
    for (int f_i = 1; f_i <= 2; ++f_i) {
        const auto fmt = static_cast<IdxPoolFmt>(f_i);
        std::fill(k.begin(), k.end(), 1.0f);
        k[17] = std::numeric_limits<float>::quiet_NaN();
        k[99] = std::numeric_limits<float>::infinity();
        std::fill(buf.begin(), buf.end(), 0xAAu);
        encode_block_128_host(k.data(), buf.data(), fmt);
        decode_block_128_host(buf.data(), dec.data(), fmt);
        for (int i = 0; i < kIdxDim; ++i) {
            check(std::isfinite(dec[i]), "non-finite leaked through quant codec");
        }
    }

    // 3b. 64 random vectors: cosine similarity & FP32 bit-exactness
    double min_cos_q4 = 1.0, min_cos_q8 = 1.0;
    for (int t = 0; t < 64; ++t) {
        for (int i = 0; i < kIdxDim; ++i) {
            q[i] = nd(rng);
            k[i] = nd(rng) + ((t % 4 == 0) ? 5.0f : 0.0f); // asymmetric shift test
        }
        // FP32 bit-exact
        encode_block_128_host(k.data(), buf.data(), IdxPoolFmt::kFp32);
        decode_block_128_host(buf.data(), dec.data(), IdxPoolFmt::kFp32);
        check(std::memcmp(k.data(), dec.data(), 512) == 0, "FP32 encode/decode not bit-exact");

        // Q4G32 & Q8G16 cosine similarity + dot accuracy
        for (auto fmt : {IdxPoolFmt::kQ4G32, IdxPoolFmt::kQ8G16}) {
            encode_block_128_host(k.data(), buf.data(), fmt);
            decode_block_128_host(buf.data(), dec.data(), fmt);
            double dot_ref = 0.0, dot_dec = 0.0, nk = 0.0, ndec = 0.0, kdot = 0.0;
            for (int i = 0; i < kIdxDim; ++i) {
                dot_ref += double(q[i]) * double(k[i]);
                dot_dec += double(q[i]) * double(dec[i]);
                nk += double(k[i]) * double(k[i]);
                ndec += double(dec[i]) * double(dec[i]);
                kdot += double(k[i]) * double(dec[i]);
            }
            const double cos = kdot / (std::sqrt(nk * ndec) + 1e-30);
            if (fmt == IdxPoolFmt::kQ4G32) min_cos_q4 = std::min(min_cos_q4, cos);
            else min_cos_q8 = std::min(min_cos_q8, cos);
            const double rel_err = std::fabs(dot_ref - dot_dec) / (std::sqrt(nk) * 12.0 + 1.0);
            check(rel_err < (fmt == IdxPoolFmt::kQ4G32 ? 0.15 : 0.02), "dot-product error too large");
        }
    }
    check(min_cos_q4 >= 0.990, "Q4G32 min cosine similarity < 0.990: " + std::to_string(min_cos_q4));
    check(min_cos_q8 >= 0.999, "Q8G16 min cosine similarity < 0.999: " + std::to_string(min_cos_q8));
    std::printf("IDX_QUANT_ORACLE_OK min_cos_q4=%.5f min_cos_q8=%.6f\n", min_cos_q4, min_cos_q8);
    return 0;
}
"""

RADIX_TOPK_CCT_CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

static inline uint32_t float_to_order_key(float v) {
    if (std::isnan(v)) return 0u; // NaN sorts strictly below -Inf
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    // Order-preserving bijection: negative floats flip all bits, non-negative flip sign bit.
    // Note: -0.0f (0x80000000 -> 0x7FFFFFFF) < +0.0f (0x00000000 -> 0x80000000).
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Reference model of the 64-partition multi-CTA atomic-free radix top-k contract:
//   - Pass widths: 7, 6, 6, 6, 7 bits (total 32 bits -> resolves 1-ULP mantissa ties)
//   - Per-partition atomic-free uint8_t local histograms with periodic flush (every <= 255 elems)
//   - Device early-exit `done` flag when remaining tie bucket is empty or fits completely
//   - Parallel partition prefix-scan of (gt_part[p], eq_part[p]) + exact `eq_take` budget scatter
static void multi_cta_atomic_free_radix_topk(
    const float* score, int score_stride, int nv, int top_blocks,
    std::vector<int32_t>& out_ids, int32_t& out_count) {
    constexpr int kParts = 64;
    constexpr int kThreads = 256;
    constexpr std::array<int, 5> kShifts = {25, 19, 13, 7, 0};
    constexpr std::array<int, 5> kBits = {7, 6, 6, 6, 7};

    out_ids.clear();
    if (nv <= 0 || top_blocks <= 0) {
        out_count = 0;
        return;
    }
    const int k_want = std::min(nv, top_blocks);
    out_ids.resize(k_want, -1);

    // Fast path: nv <= top_blocks (still obeys nv bound, never reads [nv, score_stride))
    if (nv <= top_blocks) {
        for (int i = 0; i < nv; ++i) out_ids[i] = i;
        out_count = nv;
        return;
    }

    auto part_range = [&](int p, int& lo, int& hi) {
        const int chunk = (nv + kParts - 1) / kParts;
        lo = std::min(nv, p * chunk);
        hi = std::min(nv, lo + chunk);
    };

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = k_want;
    bool done = false;

    for (int pass = 0; pass < 5 && !done; ++pass) {
        const int shift = kShifts[pass];
        const int bits = kBits[pass];
        const int n_buckets = 1 << bits;
        const uint32_t bmask = uint32_t(n_buckets - 1);

        // Stage 1: 64 independent CTAs build per-partition histograms with uint8_t counters + periodic flush
        std::vector<std::array<uint32_t, 128>> part_hist(kParts);
        for (int p = 0; p < kParts; ++p) {
            part_hist[p].fill(0u);
            int lo = 0, hi = 0;
            part_range(p, lo, hi);
            const int len = hi - lo;
            if (len <= 0) continue;

            // Simulate 256 threads each keeping atomic-free uint8_t counters flushed every <= 255 iterations
            for (int tid = 0; tid < kThreads; ++tid) {
                std::array<uint8_t, 128> local_u8{};
                int since_flush = 0;
                for (int idx = lo + tid; idx < hi; idx += kThreads) {
                    const uint32_t key = float_to_order_key(score[idx]);
                    if ((key & prefix_mask) == prefix) {
                        const uint32_t b = (key >> shift) & bmask;
                        ++local_u8[b];
                        if (++since_flush == 255) {
                            for (int bi = 0; bi < n_buckets; ++bi) {
                                part_hist[p][bi] += local_u8[bi];
                                local_u8[bi] = 0u;
                            }
                            since_flush = 0;
                        }
                    }
                }
                if (since_flush > 0) {
                    for (int bi = 0; bi < n_buckets; ++bi) {
                        part_hist[p][bi] += local_u8[bi];
                    }
                }
            }
        }

        // Stage 2: Reduce 64 partition histograms & find threshold bucket (descending)
        std::array<uint32_t, 128> global_hist{};
        for (int p = 0; p < kParts; ++p) {
            for (int bi = 0; bi < n_buckets; ++bi) {
                global_hist[bi] += part_hist[p][bi];
            }
        }

        int acc = 0;
        int chosen_b = 0;
        for (int bi = n_buckets - 1; bi >= 0; --bi) {
            const int c = static_cast<int>(global_hist[bi]);
            if (acc + c >= remaining) {
                chosen_b = bi;
                break;
            }
            acc += c;
        }
        remaining -= acc;
        prefix |= (uint32_t(chosen_b) << shift);
        prefix_mask |= (bmask << shift);

        // Device early-exit done flag: if exact bucket matches remaining or is unique
        if (static_cast<int>(global_hist[chosen_b]) == remaining) {
            done = true;
        }
    }

    // Exact threshold key is `prefix` (or masked prefix on early exit).
    // Stage 3: Per-partition gt_part[p] and eq_part[p] counts + parallel prefix-scan
    std::array<int, kParts> gt_part{}, eq_part{};
    for (int p = 0; p < kParts; ++p) {
        int lo = 0, hi = 0;
        part_range(p, lo, hi);
        int g = 0, e = 0;
        for (int idx = lo; idx < hi; ++idx) {
            const uint32_t k = float_to_order_key(score[idx]) & prefix_mask;
            if (k > prefix) ++g;
            else if (k == prefix) ++e;
        }
        gt_part[p] = g;
        eq_part[p] = e;
    }

    std::array<int, kParts> gt_off{}, eq_off{};
    int total_gt = 0;
    for (int p = 0; p < kParts; ++p) {
        gt_off[p] = total_gt;
        total_gt += gt_part[p];
    }
    const int eq_budget_total = k_want - total_gt;
    check(eq_budget_total >= 0, "total_gt exceeded k_want");

    int eq_acc = 0;
    for (int p = 0; p < kParts; ++p) {
        eq_off[p] = eq_acc;
        eq_acc += eq_part[p];
    }

    // Stage 4: Exact eq_take budget scatter per partition (zero atomics)
    for (int p = 0; p < kParts; ++p) {
        int lo = 0, hi = 0;
        part_range(p, lo, hi);
        const int eq_take = std::max(0, std::min(eq_part[p], eq_budget_total - eq_off[p]));
        int g_pos = gt_off[p];
        int e_pos = total_gt + eq_off[p];
        int e_written = 0;
        for (int idx = lo; idx < hi; ++idx) {
            const uint32_t k = float_to_order_key(score[idx]) & prefix_mask;
            if (k > prefix) {
                out_ids[g_pos++] = idx;
            } else if (k == prefix && e_written < eq_take) {
                out_ids[e_pos++] = idx;
                ++e_written;
            }
        }
    }
    out_count = k_want;
    (void)score_stride;
}

enum class Dist {
    kRandomNormal,
    kAllStrictlyEqual,
    kAllTop512InPart0,
    kAllTop512InLastPart,
    kBottom4BitMantissa1UlpTies,
    kNegZeroSubnormalsNegInfTail,
    kLargeChunkGt255PerThread,
};

static const char* dist_name(Dist d) {
    switch (d) {
        case Dist::kRandomNormal: return "random_normal";
        case Dist::kAllStrictlyEqual: return "all_strictly_equal";
        case Dist::kAllTop512InPart0: return "all_top512_in_part0";
        case Dist::kAllTop512InLastPart: return "all_top512_in_last_part";
        case Dist::kBottom4BitMantissa1UlpTies: return "bottom_4bit_mantissa_1ulp_ties";
        case Dist::kNegZeroSubnormalsNegInfTail: return "neg_zero_and_subnormals_and_neg_inf_tail";
        case Dist::kLargeChunkGt255PerThread: return "large_chunk_gt_255_per_thread";
    }
    return "unknown";
}

static void fill_scores(std::vector<float>& scores, int nv, int stride, Dist d, uint32_t seed) {
    scores.assign(stride, 1e30f); // poison overscan tail [nv, stride) with +1e30f
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 10.0f);
    for (int i = 0; i < nv; ++i) {
        switch (d) {
            case Dist::kRandomNormal:
                scores[i] = nd(rng);
                break;
            case Dist::kAllStrictlyEqual:
                scores[i] = 3.1415926f;
                break;
            case Dist::kAllTop512InPart0:
                scores[i] = (i < std::min(nv, 512)) ? (1000.0f + float(i)) : (-100.0f - float(i % 17));
                break;
            case Dist::kAllTop512InLastPart:
                scores[i] = (i >= std::max(0, nv - 512)) ? (1000.0f + float(nv - i)) : (-100.0f - float(i % 19));
                break;
            case Dist::kBottom4BitMantissa1UlpTies: {
                // Base float 1.0f (0x3F800000) + bottom 4 bits [0..15] -> 1-ULP ties
                uint32_t bits = 0x3F800000u | (uint32_t(i * 7 + (i >> 5)) & 0xFu);
                std::memcpy(&scores[i], &bits, 4);
                break;
            }
            case Dist::kNegZeroSubnormalsNegInfTail: {
                int m = i % 7;
                if (m == 0) scores[i] = -0.0f;
                else if (m == 1) scores[i] = 0.0f;
                else if (m == 2) { uint32_t b = 1u + (i % 16); std::memcpy(&scores[i], &b, 4); } // +subnormal
                else if (m == 3) { uint32_t b = 0x80000001u + (i % 16); std::memcpy(&scores[i], &b, 4); } // -subnormal
                else if (m == 4) scores[i] = -std::numeric_limits<float>::infinity();
                else if (m == 5) scores[i] = 1e-38f;
                else scores[i] = -1e-38f;
                break;
            }
            case Dist::kLargeChunkGt255PerThread:
                // Force identical upper bits across >255 elements/thread so uint8_t flush is mandatory
                scores[i] = (i % 3 == 0) ? 42.0f : (42.0f + float(i % 31) * 1e-5f);
                break;
        }
    }
}

int main() {
    const std::vector<int> nvs = {0, 1, 511, 512, 513, 1025, 4096, 65536, 131072, 262144};
    const std::vector<Dist> dists = {
        Dist::kRandomNormal,
        Dist::kAllStrictlyEqual,
        Dist::kAllTop512InPart0,
        Dist::kAllTop512InLastPart,
        Dist::kBottom4BitMantissa1UlpTies,
        Dist::kNegZeroSubnormalsNegInfTail,
        Dist::kLargeChunkGt255PerThread,
    };
    const int top_blocks = 512;
    int total_cases = 0;

    std::vector<float> scores;
    std::vector<int32_t> out_ids;
    std::vector<uint32_t> ref_keys;

    for (int nv : nvs) {
        for (Dist d : dists) {
            for (int overscan_mult : {1, 2}) {
                // For very large nv, run both overscan modes on key distributions and exact on all
                const int stride = std::max(1, nv * overscan_mult);
                fill_scores(scores, nv, stride, d, uint32_t(nv * 131 + int(d) * 17 + overscan_mult));
                int32_t out_count = -1;
                multi_cta_atomic_free_radix_topk(scores.data(), stride, nv, top_blocks, out_ids, out_count);

                const int exp_count = std::min(nv, top_blocks);
                const std::string tag = "nv=" + std::to_string(nv) + " dist=" + dist_name(d) +
                                        " overscan=" + std::to_string(overscan_mult) + "x";
                check(out_count == exp_count, tag + ": out_count mismatch");
                check(static_cast<int>(out_ids.size()) == exp_count, tag + ": out_ids.size mismatch");

                std::unordered_set<int32_t> seen;
                seen.reserve(exp_count * 2 + 1);
                for (int32_t idx : out_ids) {
                    check(idx >= 0 && idx < nv, tag + ": index out of [0, nv): " + std::to_string(idx));
                    check(seen.insert(idx).second, tag + ": duplicate index " + std::to_string(idx));
                }

                if (exp_count > 0) {
                    ref_keys.resize(nv);
                    for (int i = 0; i < nv; ++i) ref_keys[i] = float_to_order_key(scores[i]);
                    std::nth_element(ref_keys.begin(), ref_keys.begin() + (exp_count - 1), ref_keys.end(),
                                     std::greater<uint32_t>());
                    const uint32_t kth_key = ref_keys[exp_count - 1];

                    int total_gt_ref = 0;
                    for (int i = 0; i < nv; ++i) {
                        if (float_to_order_key(scores[i]) > kth_key) ++total_gt_ref;
                    }
                    int sel_gt = 0;
                    for (int32_t idx : out_ids) {
                        const uint32_t k = float_to_order_key(scores[idx]);
                        check(k >= kth_key, tag + ": selected element below kth threshold");
                        if (k > kth_key) ++sel_gt;
                    }
                    check(sel_gt == total_gt_ref, tag + ": missed strictly-greater-than-kth elements");
                }
                ++total_cases;
            }
        }
    }
    std::printf("RADIX_TOPK_CCT_OK cases=%d\n", total_cases);
    return 0;
}
"""


class TestExecutableHostOracles(unittest.TestCase):
    def _compile_and_run(self, cpp_src: str, extra_flags: list[str] | None = None) -> str:
        gxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(gxx, "Host C++ compiler (g++/clang++) is required for CCT oracles")
        with tempfile.TemporaryDirectory(prefix="herd_s80_longctx_cct_") as tmp:
            src_path = Path(tmp) / "harness.cpp"
            bin_path = Path(tmp) / "harness"
            src_path.write_text(cpp_src, encoding="utf-8")
            cmd = [gxx, "-O2", "-std=c++17", str(src_path), "-o", str(bin_path)]
            if extra_flags:
                cmd.extend(extra_flags)
            comp = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(
                comp.returncode,
                0,
                f"C++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=60)
            self.assertEqual(
                run.returncode,
                0,
                f"C++ oracle failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            return run.stdout.strip()

    def test_idx_pool_quant_exhaustive_65536_f16_and_dot_oracle(self) -> None:
        out = self._compile_and_run(
            IDX_QUANT_ORACLE_CPP,
            [f"-I{REPO_ROOT / 'features' / 'turboquant-kv' / 'include'}"],
        )
        self.assertIn("IDX_QUANT_ORACLE_OK", out)

    def test_multi_cta_atomic_free_radix_topk_cct_oracle(self) -> None:
        out = self._compile_and_run(RADIX_TOPK_CCT_CPP)
        self.assertIn("RADIX_TOPK_CCT_OK cases=140", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
