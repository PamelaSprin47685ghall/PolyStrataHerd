#!/usr/bin/env python3
"""Adversarial Constrained Combinatorial Testing (CCT) & contract suite for the
3-lever VRAM recovery plan on 2x MTT S80 4-stream shared 2M context
(`--batch 4 --max-context 1048576 --batch-mtp --lookup 0 --window 2`).

Covers:
1. Static MUSA `mp_21` & locked contract guards across:
   - features/turboquant-kv/include/idx_pool_quant.hpp
   - features/turboquant-kv/src/saw4.hip
   - features/turboquant-kv/src/attention_overhaul.hip
   - features/turboquant-kv/src/seams_cuda.cpp
   - features/grouped-moe/src/imma_repack.hip
   - features/grouped-moe/src/seams.cpp
2. Compiled Host C++ (and CUDA `nvcc` on `sm_86` when available) numerical &
   byte-layout tests against `features/turboquant-kv/include/idx_pool_quant.hpp`.
3. Adversarial `blk.40` Ring KV + `b1_vmm_lease.hpp` behavioral & boundary tests
   compiled directly against `features/turboquant-kv/include/b1_vmm_lease.hpp`.

Runs deterministically in <15s via:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_s80_2m_idx_quant_and_blk40_ring_test.py
"""
from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import load_grouped_moe_seams_sources

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

IDX_QUANT_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "idx_pool_quant.hpp"
LEASE_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "b1_vmm_lease.hpp"
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
ATTN_OVERHAUL_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
IMMA_REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
GROUPED_MOE_SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
import sys as _sys
_GM_TESTS = str(REPO_ROOT / "features" / "grouped-moe" / "tests")
if _GM_TESTS not in _sys.path:
    _sys.path.insert(0, _GM_TESTS)
from seams_loader import load_grouped_moe_seams_sources


TARGET_FILES = [
    IDX_QUANT_HPP,
    SAW4_HIP,
    ATTN_OVERHAUL_HIP,
    SEAMS_CUDA_CPP,
    IMMA_REPACK_HIP,
    GROUPED_MOE_SEAMS_CPP,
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


def extract_function_bodies(src: str, name_regex: str) -> list[tuple[str, str]]:
    """Extract (func_name, body_text) for C++/HIP/CUDA functions matching name_regex."""
    clean = strip_cpp_comments(src)
    results: list[tuple[str, str]] = []
    # Match function signature ending in '{' where name matches name_regex
    sig_re = re.compile(
        r"(?:__global__|__device__|__host__|static|inline|void|float|int|size_t|uint\d+_t|bool|auto)"
        r"[^;{]*?\b(" + name_regex + r")\s*\([^;{}]*\)\s*(?:noexcept\s*)?(?:const\s*)?\{",
        re.MULTILINE,
    )
    for m in sig_re.finditer(clean):
        fname = m.group(1)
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
                    results.append((fname, clean[start : i + 1]))
                    break
            i += 1
    return results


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
    # Collect constexpr/const int locals for dimension resolution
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


def has_cuda_gpu() -> bool:
    if not shutil.which("nvcc"):
        return False
    if shutil.which("nvidia-smi"):
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        return r.returncode == 0 and bool(r.stdout.strip())
    return False


# ---------------------------------------------------------------------------
# 1. Static MUSA mp_21 & Locked Contract Guards
# ---------------------------------------------------------------------------
class TestStaticMusaAndContracts(unittest.TestCase):
    def test_zero_retired_env_switches_across_target_files(self) -> None:
        violations: list[str] = []
        for path in TARGET_FILES:
            if not path.exists():
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for env_name in RETIRED_ENV_SWITCHES:
                if env_name in txt:
                    violations.append(f"{path.relative_to(REPO_ROOT)}: {env_name}")
        self.assertEqual(
            violations,
            [],
            f"Found retired env switch references: {violations}",
        )

    def test_fresh_env_names_and_idx_block_4_preserved(self) -> None:
        seams = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        hpp_txt = IDX_QUANT_HPP.read_text(encoding="utf-8") if IDX_QUANT_HPP.exists() else ""
        combined = seams + "\n" + hpp_txt

        self.assertIn("HERD_IDX_POOL_FMT", combined, "Missing fresh env HERD_IDX_POOL_FMT")
        for token in ("fp32", "q4", "q8"):
            self.assertRegex(
                combined,
                rf'"{token}"',
                f"HERD_IDX_POOL_FMT parser must support mode '{token}'",
            )
        self.assertIn("HERD_BLK40_RING", combined, "Missing fresh env HERD_BLK40_RING")
        # Ensure idx_block is never forced away from 4 (e.g. = 8 or = 16)
        self.assertNotRegex(
            strip_cpp_comments(seams),
            r"\bidx_block\s*=\s*(?:8|16|32)\b",
            "idx_block must remain 4 (never mutated to 8/16/32)",
        )

    def test_idx_pool_quant_hpp_contract_and_musa_safety(self) -> None:
        self.assertTrue(
            IDX_QUANT_HPP.exists(),
            f"Missing required header: {IDX_QUANT_HPP.relative_to(REPO_ROOT)}",
        )
        raw = IDX_QUANT_HPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)

        self.assertRegex(
            clean,
            r"namespace\s+herd::idx_pool_quant\b",
            "idx_pool_quant.hpp must declare namespace herd::idx_pool_quant",
        )
        self.assertRegex(
            clean,
            r"enum\s+class\s+IdxPoolFmt\s*:\s*int\b",
            "idx_pool_quant.hpp must declare enum class IdxPoolFmt : int",
        )
        for enumerator, val in (("kFp32", "0"), ("kQ4G32", "1"), ("kQ8G16", "2")):
            self.assertRegex(
                clean,
                rf"\b{enumerator}\s*=\s*{val}\b",
                f"IdxPoolFmt must define {enumerator} = {val}",
            )
        self.assertRegex(clean, r"\bblock_bytes\s*\(", "Missing block_bytes() helper")
        self.assertIn("__host__", clean, "Encode/decode helpers must be __host__ __device__")
        self.assertIn("__device__", clean, "Encode/decode helpers must be __host__ __device__")

        for pat in FORBIDDEN_MUSA_INTRINSICS:
            self.assertIsNone(
                re.search(pat, clean),
                f"Forbidden MUSA mp_21 intrinsic matching {pat!r} found in idx_pool_quant.hpp",
            )
        for pat in FORBIDDEN_ALLOC_OR_SYNC:
            self.assertIsNone(
                re.search(pat, clean),
                f"Forbidden alloc/sync call matching {pat!r} found in idx_pool_quant.hpp",
            )

    def test_saw4_and_attention_overhaul_quant_and_ring_kernels_musa_safe(self) -> None:
        saw4_txt = SAW4_HIP.read_text(encoding="utf-8")
        quant_kernels = extract_function_bodies(
            saw4_txt,
            r"\w*(?:idx_pool|idx_quant|q4g32|q8g16|quant)\w*",
        )
        # Filter to __global__ or __device__ kernel/helper functions that touch quantized idx_pool
        self.assertGreater(
            len(quant_kernels),
            0,
            "Expected quantized QSA score/store kernels in features/turboquant-kv/src/saw4.hip",
        )
        for fname, body in quant_kernels:
            for pat in FORBIDDEN_MUSA_INTRINSICS:
                self.assertIsNone(
                    re.search(pat, body),
                    f"saw4.hip kernel {fname} uses forbidden MUSA intrinsic {pat!r}",
                )
            for pat in FORBIDDEN_ALLOC_OR_SYNC:
                self.assertIsNone(
                    re.search(pat, body),
                    f"saw4.hip kernel {fname} uses forbidden alloc/sync {pat!r}",
                )
            smem = estimate_static_smem_bytes(body)
            self.assertLessEqual(
                smem,
                3072,
                f"saw4.hip kernel {fname} static SMEM {smem} B exceeds 3072 B mp_21 cap",
            )

        ov_txt = ATTN_OVERHAUL_HIP.read_text(encoding="utf-8")
        ring_kernels = extract_function_bodies(ov_txt, r"\w*ring\w*")
        self.assertGreater(
            len(ring_kernels),
            0,
            "Expected ring attention kernels/wrappers in features/turboquant-kv/src/attention_overhaul.hip",
        )
        for fname, body in ring_kernels:
            for pat in FORBIDDEN_ALLOC_OR_SYNC:
                self.assertIsNone(
                    re.search(pat, body),
                    f"attention_overhaul.hip {fname} uses forbidden alloc/sync {pat!r}",
                )
            smem = estimate_static_smem_bytes(body)
            self.assertLessEqual(
                smem,
                3072,
                f"attention_overhaul.hip {fname} static SMEM {smem} B exceeds 3072 B mp_21 cap",
            )

    def test_seams_cuda_cpp_contracts(self) -> None:
        raw = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)

        # 1. Splits idx_raw_bytes from idx_pool_bytes
        self.assertIn("idx_raw_bytes", clean, "seams_cuda.cpp must define idx_raw_bytes")
        self.assertIn("idx_pool_bytes", clean, "seams_cuda.cpp must define idx_pool_bytes")

        # 2. Archive tag mixes idx_pool_fmt into upper bits without altering low 8 bits
        tag_fns = extract_function_bodies(raw, r"q4_archive_tag")
        self.assertEqual(len(tag_fns), 1, "Expected q4_archive_tag() in seams_cuda.cpp")
        tag_body = tag_fns[0][1]
        self.assertIn("0x80u", tag_body, "q4_archive_tag must preserve 0x80u FP16 low-byte flag")
        self.assertIn("layout", tag_body, "q4_archive_tag must preserve layout low-byte bits")
        self.assertRegex(
            tag_body,
            r"<<\s*(?:8|12|16|20|24)\b",
            "q4_archive_tag must mix idx_pool_fmt into upper bits (>= bit 8)",
        )
        self.assertRegex(
            tag_body,
            r"idx_pool_fmt|IdxPoolFmt",
            "q4_archive_tag must mix idx_pool_fmt into tag",
        )

        # 3. Preserves e->seq_buf(seq, b.idx_pool) and q4_idx_store_pool_seqs( in FP32 path
        self.assertIn(
            "e->seq_buf(seq, b.idx_pool)",
            clean,
            "seams_cuda.cpp must preserve e->seq_buf(seq, b.idx_pool)",
        )
        self.assertIn(
            "q4_idx_store_pool_seqs(",
            clean,
            "seams_cuda.cpp must preserve q4_idx_store_pool_seqs( in FP32 path",
        )

        # 4. q4alloc drops `dense` when q4compressed(e) && !q4_fp16_kv_active(e)
        #    while keeping prefill_min >= 32 MiB (40 MiB target).
        alloc_fns = extract_function_bodies(raw, r"q4alloc")
        self.assertEqual(len(alloc_fns), 1, "Expected q4alloc() in seams_cuda.cpp")
        alloc_body = alloc_fns[0][1]
        self.assertRegex(
            alloc_body,
            r"q4compressed\s*\(\s*e\s*\)\s*&&\s*!\s*q4_fp16_kv_active\s*\(\s*e\s*\)",
            "q4alloc must gate dense score buffer drop on q4compressed(e) && !q4_fp16_kv_active(e)",
        )
        # Check dense is conditionally zeroed or excluded from e->score_floats_
        self.assertRegex(
            alloc_body,
            r"(?:dense\s*=\s*.*?\?\s*0|!\s*q4_fp16_kv_active\s*\(\s*e\s*\)[\s\S]{0,200}dense\s*=\s*0|"
            r"score_floats_\s*=\s*std::max\(\{\s*(?:drop_dense|.*)\s*\?\s*size_t\(0\)\s*:\s*dense)",
            "q4alloc must drop dense from e->score_floats_ when compressed & not FP16 KV",
        )
        # Check prefill_min floor >= 32 MiB (8M floats; 40 MiB = 10M floats)
        self.assertRegex(
            alloc_body,
            r"(?:40\s*<<\s*20|32\s*<<\s*20|10\s*<<\s*20|8\s*<<\s*20|prefill_min)",
            "q4alloc must keep prefill_min >= 32 MiB",
        )

    def test_grouped_moe_seams_cpp_contracts(self) -> None:
        raw = load_grouped_moe_seams_sources(GROUPED_MOE_SEAMS_CPP)
        clean = strip_cpp_comments(raw)
        lines = clean.splitlines()

        # 1. Every B.idx_pool write callsite must guard against nullptr
        idx_pool_lines = [i for i, l in enumerate(lines) if "B.idx_pool" in l]
        self.assertGreater(len(idx_pool_lines), 0, "Expected B.idx_pool callsites in grouped-moe/src/seams.cpp")
        for idx in idx_pool_lines:
            ctx = "\n".join(lines[max(0, idx - 8) : min(len(lines), idx + 4)])
            self.assertRegex(
                ctx,
                r"(?:B\.idx_pool\s*(?:!=|&&|\?)|if\s*\(\s*B\.idx_pool\b|!\s*B\.idx_pool\b)",
                f"grouped-moe/src/seams.cpp line ~{idx + 1} accesses B.idx_pool without nullptr guard:\n{ctx}",
            )

        # 2. Non-FP32 idx_pool writes routed to quantized idx_store seam
        self.assertRegex(
            clean,
            r"(?:idx_store_pool_quant|q4_idx_store_pool_quant|idx_pool_quant|idx_pool_fmt)",
            "grouped-moe/src/seams.cpp must route non-FP32 idx_pool writes to quantized idx_store seam",
        )

        # 3. All 3 O-22 callsites (sym_eval, draft_step, sym_window) gate split_lmhead with batch <= 1
        split_sites = [i for i, l in enumerate(lines) if "sym_split_lmhead_enabled_by_env()" in l]
        self.assertEqual(
            len(split_sites),
            3,
            f"Expected exactly 3 sym_split_lmhead_enabled_by_env() callsites, found {len(split_sites)}",
        )
        for idx in split_sites:
            ctx = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 6)])
            self.assertRegex(
                ctx,
                r"batch\s*<=\s*1|batch\s*==\s*1",
                f"grouped-moe/src/seams.cpp O-22 split_lmhead site around line {idx + 1} "
                f"must gate with batch <= 1:\n{ctx}",
            )


# ---------------------------------------------------------------------------
# 2. Compiled Host C++ (and CUDA sm_86) Numerical & Layout Tests
# ---------------------------------------------------------------------------
HOST_QUANT_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <idx_pool_quant.hpp>

using herd::idx_pool_quant::IdxPoolFmt;
using herd::idx_pool_quant::block_bytes;
using herd::idx_pool_quant::encode_block_128_host;
using herd::idx_pool_quant::decode_block_128_host;

static_assert(static_cast<int>(IdxPoolFmt::kFp32) == 0, "kFp32 != 0");
static_assert(static_cast<int>(IdxPoolFmt::kQ4G32) == 1, "kQ4G32 != 1");
static_assert(static_cast<int>(IdxPoolFmt::kQ8G16) == 2, "kQ8G16 != 2");

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

static float fp16_to_f32_ref(uint16_t h) {
    uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static void ref_decode_q4g32_raw(const uint8_t* buf, float out[128]) {
    // Exact 80 B layout: 64 B packed 4-bit nibbles + 4x uint16_t scale_f16 (offset 64) + 4x uint16_t min_f16 (offset 72)
    for (int g = 0; g < 4; ++g) {
        uint16_t sc_h = 0, mn_h = 0;
        std::memcpy(&sc_h, buf + 64 + 2 * g, 2);
        std::memcpy(&mn_h, buf + 72 + 2 * g, 2);
        const float sc = fp16_to_f32_ref(sc_h);
        const float mn = fp16_to_f32_ref(mn_h);
        for (int j = 0; j < 32; ++j) {
            const int idx = g * 32 + j;
            const uint8_t byte = buf[idx >> 1];
            const uint8_t q = (idx & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            out[idx] = std::fma(float(q), sc, mn);
        }
    }
}

static void ref_decode_q8g16_raw(const uint8_t* buf, float out[128]) {
    // Exact 144 B layout: 128 B signed int8 (offset 0) + 8x uint16_t scale_f16 (offset 128)
    const int8_t* qs = reinterpret_cast<const int8_t*>(buf);
    for (int g = 0; g < 8; ++g) {
        uint16_t sc_h = 0;
        std::memcpy(&sc_h, buf + 128 + 2 * g, 2);
        const float sc = fp16_to_f32_ref(sc_h);
        for (int j = 0; j < 16; ++j) {
            const int idx = g * 16 + j;
            out[idx] = sc * float(qs[idx]);
        }
    }
}

static void test_block_bytes_and_alignment() {
    const size_t b_fp32 = block_bytes(IdxPoolFmt::kFp32);
    const size_t b_q4 = block_bytes(IdxPoolFmt::kQ4G32);
    const size_t b_q8 = block_bytes(IdxPoolFmt::kQ8G16);
    check(b_fp32 == 512, "block_bytes(kFp32) != 512");
    check(b_q4 == 80, "block_bytes(kQ4G32) != 80");
    check(b_q8 == 144, "block_bytes(kQ8G16) != 144");
    check((b_fp32 % 16) == 0 && (b_q4 % 16) == 0 && (b_q8 % 16) == 0,
          "block_bytes must be 16-byte aligned");
}

static void test_layout_and_edge_cases() {
    std::vector<std::pair<std::string, std::vector<float>>> cases;
    cases.push_back({"all_zeros", std::vector<float>(128, 0.0f)});
    cases.push_back({"const_pos", std::vector<float>(128, 3.25f)});
    cases.push_back({"const_neg", std::vector<float>(128, -2.5f)});
    {
        std::vector<float> v(128, 0.01f);
        v[17] = 500.0f;
        v[99] = -400.0f;
        cases.push_back({"spike_outlier", std::move(v)});
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = -0.1f - 0.05f * float(i);
        cases.push_back({"negative_only", std::move(v)});
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = (i & 1 ? 1.0f : -1.0f) * 1e-20f * float(i + 1);
        cases.push_back({"subnormals", std::move(v)});
    }

    uint8_t buf_q4[80];
    uint8_t buf_q8[144];
    float dec_q4[128], ref_q4[128];
    float dec_q8[128], ref_q8[128];

    for (const auto& kv : cases) {
        std::memset(buf_q4, 0xA5, sizeof(buf_q4));
        std::memset(buf_q8, 0x5A, sizeof(buf_q8));

        encode_block_128_host(kv.second.data(), buf_q4, IdxPoolFmt::kQ4G32);
        decode_block_128_host(buf_q4, dec_q4, IdxPoolFmt::kQ4G32);
        ref_decode_q4g32_raw(buf_q4, ref_q4);

        encode_block_128_host(kv.second.data(), buf_q8, IdxPoolFmt::kQ8G16);
        decode_block_128_host(buf_q8, dec_q8, IdxPoolFmt::kQ8G16);
        ref_decode_q8g16_raw(buf_q8, ref_q8);

        for (int i = 0; i < 128; ++i) {
            check(std::isfinite(dec_q4[i]), kv.first + ": Q4 produced NaN/Inf");
            check(std::isfinite(dec_q8[i]), kv.first + ": Q8 produced NaN/Inf");
            check(std::fabs(dec_q4[i] - ref_q4[i]) <= 1e-5f * (1.0f + std::fabs(ref_q4[i])),
                  kv.first + ": Q4 byte layout mismatch vs 80B spec at lane " + std::to_string(i));
            check(std::fabs(dec_q8[i] - ref_q8[i]) <= 1e-5f * (1.0f + std::fabs(ref_q8[i])),
                  kv.first + ": Q8 byte layout mismatch vs 144B spec at lane " + std::to_string(i));
        }
    }
}

static void rmsnorm_128(float* v) {
    double ss = 0.0;
    for (int i = 0; i < 128; ++i) ss += double(v[i]) * double(v[i]);
    float inv = float(1.0 / std::sqrt(ss / 128.0 + 1e-6));
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

static void test_qsa_4head_relu_recall() {
    constexpr int N = 4096;
    constexpr int K = 64;
    constexpr int H = 4;
    constexpr int D = 128;

    std::mt19937 rng(20261230);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    float q[H][D];
    const float w[H] = {0.35f, 0.25f, 0.22f, 0.18f};
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) q[h][d] = norm(rng);
        rmsnorm_128(q[h]);
    }

    std::vector<float> keys(N * D);
    for (int i = 0; i < N; ++i) {
        float* k = keys.data() + i * D;
        for (int d = 0; d < D; ++d) k[d] = norm(rng);
        if (i < K) {
            const float gain = 0.55f + 0.01f * float(K - i);
            for (int d = 0; d < D; ++d) {
                float mix = 0.0f;
                for (int h = 0; h < H; ++h) mix += w[h] * q[h][d];
                k[d] += gain * mix;
            }
        }
        rmsnorm_128(k);
    }

    auto score_vec = [&](const float* k) -> float {
        float s = 0.0f;
        for (int h = 0; h < H; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q[h][d] * k[d];
            if (dot > 0.0f) s += w[h] * dot;
        }
        return s;
    };

    std::vector<float> s_fp32(N), s_q4(N), s_q8(N);
    uint8_t buf_q4[80], buf_q8[144];
    float dk4[D], dk8[D];

    for (int i = 0; i < N; ++i) {
        const float* k = keys.data() + i * D;
        s_fp32[i] = score_vec(k);

        encode_block_128_host(k, buf_q4, IdxPoolFmt::kQ4G32);
        decode_block_128_host(buf_q4, dk4, IdxPoolFmt::kQ4G32);
        s_q4[i] = score_vec(dk4);

        encode_block_128_host(k, buf_q8, IdxPoolFmt::kQ8G16);
        decode_block_128_host(buf_q8, dk8, IdxPoolFmt::kQ8G16);
        s_q8[i] = score_vec(dk8);
    }

    auto metrics = [&](const std::vector<float>& approx,
                       double& cos_out, double& recall_out, double& mass_out) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < N; ++i) {
            dot += double(s_fp32[i]) * double(approx[i]);
            na += double(s_fp32[i]) * double(s_fp32[i]);
            nb += double(approx[i]) * double(approx[i]);
        }
        cos_out = dot / (std::sqrt(na * nb) + 1e-18);

        std::vector<int> ord_ref(N), ord_app(N);
        std::iota(ord_ref.begin(), ord_ref.end(), 0);
        std::iota(ord_app.begin(), ord_app.end(), 0);
        std::partial_sort(ord_ref.begin(), ord_ref.begin() + K, ord_ref.end(),
                          [&](int a, int b) { return s_fp32[a] > s_fp32[b]; });
        std::partial_sort(ord_app.begin(), ord_app.begin() + K, ord_app.end(),
                          [&](int a, int b) { return approx[a] > approx[b]; });

        std::vector<uint8_t> in_ref(N, 0);
        double ref_mass = 0.0, app_mass = 0.0;
        for (int j = 0; j < K; ++j) {
            in_ref[ord_ref[j]] = 1;
            ref_mass += double(s_fp32[ord_ref[j]]);
        }
        int hits = 0;
        for (int j = 0; j < K; ++j) {
            if (in_ref[ord_app[j]]) ++hits;
            app_mass += double(s_fp32[ord_app[j]]);
        }
        recall_out = double(hits) / double(K);
        mass_out = app_mass / (ref_mass + 1e-18);
    };

    double c4 = 0, r4 = 0, m4 = 0;
    double c8 = 0, r8 = 0, m8 = 0;
    metrics(s_q4, c4, r4, m4);
    metrics(s_q8, c8, r8, m8);

    std::printf("Q4_asym_g32: cos=%.6f recall=%.4f mass=%.6f\n", c4, r4, m4);
    std::printf("Q8_sym_g16:  cos=%.6f recall=%.4f mass=%.6f\n", c8, r8, m8);

    check(c4 >= 0.994, "Q4 cosine < 0.994");
    check(r4 >= 0.980, "Q4 top-k recall < 0.980");
    check(m4 >= 0.993, "Q4 score mass < 0.993");

    check(c8 >= 0.9999, "Q8 cosine < 0.9999");
    check(r8 >= 0.985, "Q8 top-k recall < 0.985");
    check(m8 >= 0.9999, "Q8 score mass < 0.9999");
}

int main() {
    test_block_bytes_and_alignment();
    test_layout_and_edge_cases();
    test_qsa_4head_relu_recall();
    std::printf("ALL_HOST_QUANT_CHECKS_PASSED\n");
    return 0;
}
"""

CUDA_QUANT_AND_RING_HARNESS_CU = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <idx_pool_quant.hpp>

using herd::idx_pool_quant::IdxPoolFmt;
using herd::idx_pool_quant::encode_block_128_host;
using herd::idx_pool_quant::decode_block_128_host;

static void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

__global__ void k_test_quant_roundtrip(
    const float* __restrict__ in_vecs,
    uint8_t* __restrict__ out_q4_bytes,
    float* __restrict__ out_q4_dec,
    uint8_t* __restrict__ out_q8_bytes,
    float* __restrict__ out_q8_dec,
    int n_vecs) {
    const int v = blockIdx.x;
    if (v >= n_vecs) return;
    __shared__ float s_vec[128];
    const int tid = threadIdx.x;
    if (tid < 128) s_vec[tid] = in_vecs[v * 128 + tid];
    __syncthreads();

    herd::idx_pool_quant::encode_block_128_smem(s_vec, out_q4_bytes + v * 80, tid, IdxPoolFmt::kQ4G32);
    herd::idx_pool_quant::encode_block_128_smem(s_vec, out_q8_bytes + v * 144, tid, IdxPoolFmt::kQ8G16);
    __syncthreads();

    if (tid < 32) {
        const float4 d4 = herd::idx_pool_quant::decode_lane4(out_q4_bytes + v * 80, tid, IdxPoolFmt::kQ4G32);
        const float4 d8 = herd::idx_pool_quant::decode_lane4(out_q8_bytes + v * 144, tid, IdxPoolFmt::kQ8G16);
        out_q4_dec[v * 128 + tid * 4 + 0] = d4.x;
        out_q4_dec[v * 128 + tid * 4 + 1] = d4.y;
        out_q4_dec[v * 128 + tid * 4 + 2] = d4.z;
        out_q4_dec[v * 128 + tid * 4 + 3] = d4.w;
        out_q8_dec[v * 128 + tid * 4 + 0] = d8.x;
        out_q8_dec[v * 128 + tid * 4 + 1] = d8.y;
        out_q8_dec[v * 128 + tid * 4 + 2] = d8.z;
        out_q8_dec[v * 128 + tid * 4 + 3] = d8.w;
    }
}

__global__ void k_test_ring_wrap(
    const int64_t* __restrict__ positions,
    int n_pos,
    int64_t ring,
    int64_t* __restrict__ out_k_lo,
    int64_t* __restrict__ out_n_vis,
    int64_t* __restrict__ out_first_phys,
    int64_t* __restrict__ out_last_phys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pos) return;
    const int64_t pos = positions[i];
    const int64_t k_lo = (pos + 1 > ring) ? (pos + 1 - ring) : 0;
    const int64_t n_vis = (pos + 1 < ring) ? (pos + 1) : ring;
    out_k_lo[i] = k_lo;
    out_n_vis[i] = n_vis;
    out_first_phys[i] = (k_lo + 0) & (ring - 1);
    out_last_phys[i] = (k_lo + (n_vis - 1)) & (ring - 1);
}

int main() {
    constexpr int NV = 4;
    std::vector<float> h_in(NV * 128, 0.0f);
    for (int i = 0; i < 128; ++i) h_in[0 * 128 + i] = -1.5f + 0.025f * float(i);
    for (int i = 0; i < 128; ++i) h_in[2 * 128 + i] = -0.75f;
    for (int i = 0; i < 128; ++i) h_in[3 * 128 + i] = -0.05f * float(i % 7);
    h_in[3 * 128 + 42] = 123.5f;

    std::vector<uint8_t> h_q4_ref(NV * 80), h_q8_ref(NV * 144);
    std::vector<float> h_q4_dec_ref(NV * 128), h_q8_dec_ref(NV * 128);
    for (int v = 0; v < NV; ++v) {
        encode_block_128_host(h_in.data() + v * 128, h_q4_ref.data() + v * 80, IdxPoolFmt::kQ4G32);
        decode_block_128_host(h_q4_ref.data() + v * 80, h_q4_dec_ref.data() + v * 128, IdxPoolFmt::kQ4G32);
        encode_block_128_host(h_in.data() + v * 128, h_q8_ref.data() + v * 144, IdxPoolFmt::kQ8G16);
        decode_block_128_host(h_q8_ref.data() + v * 144, h_q8_dec_ref.data() + v * 128, IdxPoolFmt::kQ8G16);
    }

    float *d_in = nullptr, *d_q4_dec = nullptr, *d_q8_dec = nullptr;
    uint8_t *d_q4_b = nullptr, *d_q8_b = nullptr;
    ck(cudaMalloc(&d_in, NV * 128 * sizeof(float)), "malloc d_in");
    ck(cudaMalloc(&d_q4_b, NV * 80), "malloc d_q4_b");
    ck(cudaMalloc(&d_q8_b, NV * 144), "malloc d_q8_b");
    ck(cudaMalloc(&d_q4_dec, NV * 128 * sizeof(float)), "malloc d_q4_dec");
    ck(cudaMalloc(&d_q8_dec, NV * 128 * sizeof(float)), "malloc d_q8_dec");
    ck(cudaMemcpy(d_in, h_in.data(), NV * 128 * sizeof(float), cudaMemcpyHostToDevice), "h2d in");

    k_test_quant_roundtrip<<<NV, 128>>>(d_in, d_q4_b, d_q4_dec, d_q8_b, d_q8_dec, NV);
    ck(cudaDeviceSynchronize(), "sync quant");

    std::vector<uint8_t> h_q4_gpu(NV * 80), h_q8_gpu(NV * 144);
    std::vector<float> h_q4_dec_gpu(NV * 128), h_q8_dec_gpu(NV * 128);
    ck(cudaMemcpy(h_q4_gpu.data(), d_q4_b, NV * 80, cudaMemcpyDeviceToHost), "d2h q4_b");
    ck(cudaMemcpy(h_q8_gpu.data(), d_q8_b, NV * 144, cudaMemcpyDeviceToHost), "d2h q8_b");
    ck(cudaMemcpy(h_q4_dec_gpu.data(), d_q4_dec, NV * 128 * sizeof(float), cudaMemcpyDeviceToHost), "d2h q4_dec");
    ck(cudaMemcpy(h_q8_dec_gpu.data(), d_q8_dec, NV * 128 * sizeof(float), cudaMemcpyDeviceToHost), "d2h q8_dec");

    if (h_q4_gpu != h_q4_ref || h_q8_gpu != h_q8_ref ||
        std::memcmp(h_q4_dec_gpu.data(), h_q4_dec_ref.data(), NV * 128 * sizeof(float)) != 0 ||
        std::memcmp(h_q8_dec_gpu.data(), h_q8_dec_ref.data(), NV * 128 * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: GPU device encode + lane4 decode does not match host bit-for-bit\n");
        return 1;
    }

    constexpr int64_t R = 8192;
    const std::vector<int64_t> h_pos = {0, 1, R - 1, R, R + 1, 2 * R + 37, 1048575};
    const int NP = int(h_pos.size());
    int64_t *d_pos = nullptr, *d_lo = nullptr, *d_nv = nullptr, *d_fp = nullptr, *d_lp = nullptr;
    ck(cudaMalloc(&d_pos, NP * sizeof(int64_t)), "malloc d_pos");
    ck(cudaMalloc(&d_lo, NP * sizeof(int64_t)), "malloc d_lo");
    ck(cudaMalloc(&d_nv, NP * sizeof(int64_t)), "malloc d_nv");
    ck(cudaMalloc(&d_fp, NP * sizeof(int64_t)), "malloc d_fp");
    ck(cudaMalloc(&d_lp, NP * sizeof(int64_t)), "malloc d_lp");
    ck(cudaMemcpy(d_pos, h_pos.data(), NP * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d pos");

    k_test_ring_wrap<<<1, 32>>>(d_pos, NP, R, d_lo, d_nv, d_fp, d_lp);
    ck(cudaDeviceSynchronize(), "sync ring");

    std::vector<int64_t> h_lo(NP), h_nv(NP), h_fp(NP), h_lp(NP);
    ck(cudaMemcpy(h_lo.data(), d_lo, NP * sizeof(int64_t), cudaMemcpyDeviceToHost), "d2h lo");
    ck(cudaMemcpy(h_nv.data(), d_nv, NP * sizeof(int64_t), cudaMemcpyDeviceToHost), "d2h nv");
    ck(cudaMemcpy(h_fp.data(), d_fp, NP * sizeof(int64_t), cudaMemcpyDeviceToHost), "d2h fp");
    ck(cudaMemcpy(h_lp.data(), d_lp, NP * sizeof(int64_t), cudaMemcpyDeviceToHost), "d2h lp");

    for (int i = 0; i < NP; ++i) {
        const int64_t pos = h_pos[i];
        const int64_t exp_lo = pos + 1 > R ? pos + 1 - R : 0;
        const int64_t exp_nv = pos + 1 < R ? pos + 1 : R;
        const int64_t exp_fp = exp_lo & (R - 1);
        const int64_t exp_lp = pos & (R - 1);
        if (h_lo[i] != exp_lo || h_nv[i] != exp_nv || h_fp[i] != exp_fp || h_lp[i] != exp_lp) {
            std::fprintf(stderr, "FAIL: ring wrap mismatch at pos=%lld\n", (long long)pos);
            return 1;
        }
    }

    cudaFree(d_in); cudaFree(d_q4_b); cudaFree(d_q8_b); cudaFree(d_q4_dec); cudaFree(d_q8_dec);
    cudaFree(d_pos); cudaFree(d_lo); cudaFree(d_nv); cudaFree(d_fp); cudaFree(d_lp);
    std::printf("ALL_CUDA_QUANT_AND_RING_CHECKS_PASSED\n");
    return 0;
}
"""


class TestCompiledQuantNumericalAndCuda(unittest.TestCase):
    def test_host_cpp_layout_edges_and_qsa_recall(self) -> None:
        self.assertTrue(
            IDX_QUANT_HPP.exists(),
            f"Missing {IDX_QUANT_HPP.relative_to(REPO_ROOT)}; cannot run compiled numerical tests",
        )
        with tempfile.TemporaryDirectory(prefix="herd_idx_quant_host_") as td:
            cpp = Path(td) / "harness.cpp"
            exe = Path(td) / "harness"
            cpp.write_text(HOST_QUANT_HARNESS_CPP, encoding="utf-8")
            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    f"-I{IDX_QUANT_HPP.parent}",
                    str(cpp),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"Host C++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(
                run.returncode,
                0,
                f"Host C++ quant test failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL_HOST_QUANT_CHECKS_PASSED", run.stdout)

    def test_cuda_sm86_device_roundtrip_and_ring_wrap(self) -> None:
        if not has_cuda_gpu():
            self.skipTest("nvcc or NVIDIA GPU unavailable")
        self.assertTrue(
            IDX_QUANT_HPP.exists(),
            f"Missing {IDX_QUANT_HPP.relative_to(REPO_ROOT)}; cannot run CUDA sm_86 tests",
        )
        with tempfile.TemporaryDirectory(prefix="herd_idx_quant_cuda_") as td:
            cu = Path(td) / "harness.cu"
            exe = Path(td) / "harness_cuda"
            cu.write_text(CUDA_QUANT_AND_RING_HARNESS_CU, encoding="utf-8")
            comp = subprocess.run(
                [
                    "nvcc",
                    "-arch=sm_86",
                    "-std=c++17",
                    "-O2",
                    f"-I{IDX_QUANT_HPP.parent}",
                    str(cu),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"nvcc compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(
                run.returncode,
                0,
                f"CUDA sm_86 quant/ring test failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL_CUDA_QUANT_AND_RING_CHECKS_PASSED", run.stdout)


# ---------------------------------------------------------------------------
# 3. Adversarial blk.40 Ring KV + b1_vmm_lease.hpp Behavioral & Boundary Tests
# ---------------------------------------------------------------------------
MOCK_ENV_HPP = r"""#pragma once
namespace herd {
inline bool seam_trace_enabled() noexcept { return false; }
}
"""

MOCK_RUNTIME_HPP = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToDevice = 3;

namespace mock_rt {

struct SlabInfo {
    uint8_t* base = nullptr;
    size_t cap_bytes = 0;
    size_t mapped_bytes = 0;
    bool is_kv = false;
    int seq_hint = -1;
};

inline std::unordered_map<void*, SlabInfo>& slabs() {
    static std::unordered_map<void*, SlabInfo> s;
    return s;
}

inline int& current_device() {
    static int d = 0;
    return d;
}

inline void register_slab(void* p, size_t cap_bytes, bool is_kv, int seq_hint) {
    slabs()[p] = SlabInfo{static_cast<uint8_t*>(p), cap_bytes, is_kv ? 0 : cap_bytes, is_kv, seq_hint};
}

inline void set_mapped(void* p, size_t mapped_bytes) {
    auto it = slabs().find(p);
    if (it == slabs().end()) throw std::runtime_error("mock_rt: unknown slab");
    if (mapped_bytes > it->second.cap_bytes) throw std::runtime_error("mock_rt: mapped > cap");
    it->second.mapped_bytes = mapped_bytes;
}

inline void check_access(const void* p, size_t nbytes, const char* role) {
    if (nbytes == 0) return;
    auto it = slabs().find(const_cast<void*>(p));
    if (it == slabs().end()) throw std::runtime_error(std::string("mock_rt: unregistered ") + role);
    if (nbytes > it->second.mapped_bytes) {
        throw std::runtime_error(
            std::string("mock_rt: OOB ") + role + " (" + std::to_string(nbytes) +
            " > " + std::to_string(it->second.mapped_bytes) + ")");
    }
}

}  // namespace mock_rt

inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = mock_rt::current_device();
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int dev) {
    mock_rt::current_device() = dev;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, int, cudaStream_t) {
    mock_rt::check_access(src, count, "src");
    mock_rt::check_access(dst, count, "dst");
    if (count > 0 && dst != src) std::memcpy(dst, src, count);
    return cudaSuccess;
}

namespace strata::poly {
inline void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("ck failed: ") + what);
}
inline cudaStream_t cs(void* st) { return st; }
}  // namespace strata::poly
"""

MOCK_ENGINE_HPP = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include <runtime.hpp>

namespace strata::poly {

struct Engine {
    struct Options {
        int batch = 4;
        bool kv_grow = true;
        int64_t max_context = 1048576;
    };
    struct Kv {
        void* p = nullptr;
        size_t mapped = 0;
        size_t bytes = 0;
        int per = 1;
    };
    struct Buf {
        void* p = nullptr;
        size_t bytes = 0;
        int per = 0;
    };
    struct Image {};
    struct Seq {
        int64_t pos = 0;
        int64_t kv_rows = 0;
        int64_t kv_reach = 0;
        int64_t ahead_pos = -1;
        float* state = nullptr;
        std::vector<Kv> kv;
        std::vector<Buf> bufs;
        std::vector<Image> images;
    };

    Options opt_;
    bool vmm_ = true;
    bool pool_on_ = false;
    int device_ = 0;
    void* st_ = reinterpret_cast<void*>(0x1);
    int bound_ = 0;
    int win_ = 0;
    int64_t pos_ = 0;
    int64_t kv_rows_ = 0;
    int64_t kv_reach_ = 0;
    int64_t ahead_pos_ = -1;
    float* state_ = nullptr;
    size_t state_n_ = 0;
    std::vector<Kv> kv_;
    std::vector<Buf> bufs_;
    std::vector<Image> images_;
    uint64_t images_set_ = 0;
    std::vector<Seq> seqs_;
    std::unique_ptr<Engine> next_;

    uint64_t rec_call_ = 0;
    size_t again_ = SIZE_MAX;
    std::vector<std::unique_ptr<uint8_t[]>> owned_mem_;

    virtual ~Engine() = default;
    int sequences() const noexcept { return static_cast<int>(seqs_.size()); }

    void park_bound() {
        auto& s = seqs_[size_t(bound_)];
        s.pos = pos_;
        s.kv_rows = kv_rows_;
        s.kv_reach = kv_reach_;
        s.ahead_pos = ahead_pos_;
        s.state = state_;
        s.kv = std::move(kv_);
        s.bufs = std::move(bufs_);
        s.images = std::move(images_);
    }

    void take_bound(int idx) {
        bound_ = idx;
        auto& s = seqs_[size_t(bound_)];
        pos_ = s.pos;
        kv_rows_ = s.kv_rows;
        kv_reach_ = s.kv_reach;
        ahead_pos_ = s.ahead_pos;
        state_ = s.state;
        kv_ = std::move(s.kv);
        bufs_ = std::move(s.bufs);
        images_ = std::move(s.images);
    }

    void hold(int s) {
        if (s < 0 || s >= sequences()) throw std::out_of_range("hold");
        if (s == bound_) return;
        park_bound();
        take_bound(s);
    }

    void drop_recordings() {}
    void trim_step_graphs(int, bool) {}
    void clear_arch_graphs() {}
    void alloc_caches() {}
    void on_copy_seq(int, int) {}

    void vmm_unmap(Kv& k, size_t keep_bytes) {
        if (keep_bytes > k.mapped) throw std::logic_error("vmm_unmap");
        k.mapped = keep_bytes;
        mock_rt::set_mapped(k.p, keep_bytes);
    }

    void cover(int64_t end) {
        if (end <= kv_rows_) {
            kv_reach_ = std::max(kv_reach_, end);
            return;
        }
        for (auto& k : kv_) {
            size_t blocks = (size_t(end) + size_t(k.per) - 1) / size_t(k.per);
            size_t need = blocks * k.bytes;
            if (need > k.mapped) {
                k.mapped = need;
                mock_rt::set_mapped(k.p, need);
            }
        }
        kv_rows_ = end;
        kv_reach_ = std::max(kv_reach_, end);
    }

    uint8_t* alloc_backing(size_t cap_bytes, bool is_kv, int seq_hint) {
        owned_mem_.push_back(std::make_unique<uint8_t[]>(cap_bytes));
        uint8_t* p = owned_mem_.back().get();
        std::memset(p, 0, cap_bytes);
        mock_rt::register_slab(p, cap_bytes, is_kv, seq_hint);
        return p;
    }

    // Build layers 0..39 (10 full-attention layers modeled as kv_alloc per=1 + per=4)
    // and blk.40 (MTP ring KV) as seq_alloc per=0 with R=8192 rows (compact bytes/row to keep RAM tiny).
    void init_blk40_ring_model(int batch, int64_t max_ctx, size_t ring_rows) {
        opt_.batch = batch;
        opt_.kv_grow = true;
        opt_.max_context = max_ctx;
        vmm_ = true;
        pool_on_ = false;
        device_ = 0;
        state_n_ = 16;
        seqs_.clear();
        seqs_.resize(size_t(batch + 1));

        // 2 representative layers from 0..39 (per=1 K/V + per=4 Q4 idx_pool) + blk.40 ring (per=0)
        // Use small per-row byte widths so 524,288 rows fits comfortably in <30 MB host RAM.
        constexpr size_t kKvBytesPerRow = 4;      // layers 0..39 KV plane (per=1)
        constexpr size_t kIdxPoolBytesPer4 = 16;  // layers 0..39 idx_pool (per=4)
        const size_t blk40_ring_bytes = ring_rows * 4;  // blk.40 ring KV (per=0, R=8192 -> 32 KiB)

        for (int s = 0; s <= batch; ++s) {
            auto& sq = seqs_[size_t(s)];
            sq.pos = 0;
            sq.kv_rows = 0;
            sq.kv_reach = 0;
            sq.ahead_pos = -1;

            uint8_t* l0_kv = alloc_backing(size_t(max_ctx) * kKvBytesPerRow, true, s);
            uint8_t* l0_idx = alloc_backing(size_t((max_ctx + 3) / 4) * kIdxPoolBytesPer4, true, s);
            uint8_t* blk40_k_ring = alloc_backing(blk40_ring_bytes, false, s);
            uint8_t* blk40_v_ring = alloc_backing(blk40_ring_bytes, false, s);
            uint8_t* st = alloc_backing(state_n_ * sizeof(float), false, s);

            sq.kv = {
                Kv{l0_kv, 0, kKvBytesPerRow, 1},
                Kv{l0_idx, 0, kIdxPoolBytesPer4, 4},
            };
            sq.bufs = {
                Buf{l0_kv, kKvBytesPerRow, 1},
                Buf{l0_idx, kIdxPoolBytesPer4, 4},
                Buf{blk40_k_ring, blk40_ring_bytes, 0},  // blk.40 K ring (per == 0)
                Buf{blk40_v_ring, blk40_ring_bytes, 0},  // blk.40 V ring (per == 0)
            };
            sq.state = reinterpret_cast<float*>(st);
        }
        bound_ = 0;
        take_bound(0);
    }
};

struct Qwen4 : public Engine {};
struct Qwen35 : public Engine {};

}  // namespace strata::poly
"""

MOCK_QWEN4_HPP = "#pragma once\n#include <engine.hpp>\n"
MOCK_QWEN35_HPP = "#pragma once\n#include <engine.hpp>\n"

BLK40_VMM_HARNESS_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <b1_vmm_lease.hpp>

using strata::poly::Engine;
using strata::poly::Qwen4;
namespace b1_vmm = herd::turbo_kv::b1_vmm;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

int main() {
    constexpr int64_t kMaxCtx = 600000;
    constexpr int64_t kPos = 524288;  // >> R = 8192
    constexpr size_t kRing = 8192;
    constexpr size_t kRingBytes = kRing * 4;

    Qwen4 eng;
    eng.init_blk40_ring_model(/*batch=*/4, kMaxCtx, kRing);

    // 1. eligible() must return true when layers 0..39 use kv_alloc (per=1, per=4)
    //    and blk.40 uses seq_alloc (per=0, R=8192).
    check(b1_vmm::eligible(&eng), "eligible() must be true with blk.40 per==0 ring");

    // Populate seq 0 up to pos = 524288 (> 8192)
    eng.hold(0);
    eng.cover(kPos);
    eng.pos_ = kPos;

    // Sentinel patterns in layers 0..39 KV + idx_pool and blk.40 K/V rings
    auto* l0_kv_0 = static_cast<uint8_t*>(eng.bufs_[0].p);
    auto* l0_idx_0 = static_cast<uint8_t*>(eng.bufs_[1].p);
    auto* b40_k_0 = static_cast<uint8_t*>(eng.bufs_[2].p);
    auto* b40_v_0 = static_cast<uint8_t*>(eng.bufs_[3].p);

    l0_kv_0[0] = 0x11;
    l0_kv_0[size_t(kPos - 1) * 4 + 3] = 0x22;
    l0_idx_0[0] = 0x33;
    l0_idx_0[size_t((kPos - 1) / 4) * 16 + 15] = 0x44;
    for (size_t i = 0; i < kRingBytes; ++i) {
        b40_k_0[i] = uint8_t((i * 7 + 13) & 0xFF);
        b40_v_0[i] = uint8_t((i * 11 + 29) & 0xFF);
    }

    void* const orig_seq0_b40_k = eng.bufs_[2].p;
    void* const orig_seq1_b40_k = eng.seqs_[1].bufs[2].p;
    void* const orig_seq2_b40_k = eng.seqs_[2].bufs[2].p;

    // 2. try_copy_seq_move(0 -> 1): swaps per>0 KV slabs, skips blk.40 in swap,
    //    and copies blk.40 per==0 ring verbatim into seq 1's own ring buffer.
    bool moved01 = b1_vmm::try_copy_seq_move(
        &eng, 0, 1,
        [](Engine*, int, int64_t) {},
        [](Engine*) {});
    check(moved01, "try_copy_seq_move(0 -> 1) failed");
    check(b1_vmm::get_lease(&eng).lent_to == 1, "lease must point to seq 1");

    // Verify blk.40 ring pointer was NOT swapped (still distinct per-seq backing)
    eng.hold(0);
    check(eng.bufs_[2].p == orig_seq0_b40_k, "seq 0 blk.40 ring pointer must NOT be swapped");
    eng.hold(1);
    check(eng.bufs_[2].p == orig_seq1_b40_k, "seq 1 blk.40 ring pointer must NOT be swapped");
    check(eng.pos_ == kPos, "seq 1 pos mismatch");
    check(std::memcmp(eng.bufs_[2].p, orig_seq0_b40_k, kRingBytes) == 0,
          "seq 1 blk.40 K ring must be copied verbatim");
    check(std::memcmp(eng.bufs_[3].p, b40_v_0, kRingBytes) == 0,
          "seq 1 blk.40 V ring must be copied verbatim");

    // 3. try_copy_seq_move(0 -> 2): invokes copy_kv_prefix_from_seq(1 -> 2, 524288).
    //    Must NOT OOB on blk.40's R=8192 (32 KiB) ring even though pos=524288 >> 8192!
    bool moved02 = b1_vmm::try_copy_seq_move(
        &eng, 0, 2,
        [](Engine*, int, int64_t) {},
        [](Engine*) {});
    check(moved02, "try_copy_seq_move(0 -> 2) failed");
    eng.hold(2);
    check(eng.bufs_[2].p == orig_seq2_b40_k, "seq 2 blk.40 ring pointer must remain distinct");
    check(eng.pos_ == kPos, "seq 2 pos mismatch");
    auto* l0_kv_2 = static_cast<uint8_t*>(eng.bufs_[0].p);
    auto* l0_idx_2 = static_cast<uint8_t*>(eng.bufs_[1].p);
    check(l0_kv_2[0] == 0x11 && l0_kv_2[size_t(kPos - 1) * 4 + 3] == 0x22,
          "seq 2 layers 0..39 per=1 KV prefix copy mismatch");
    check(l0_idx_2[0] == 0x33 && l0_idx_2[size_t((kPos - 1) / 4) * 16 + 15] == 0x44,
          "seq 2 layers 0..39 per=4 idx_pool prefix copy mismatch");
    check(std::memcmp(eng.bufs_[2].p, orig_seq0_b40_k, kRingBytes) == 0,
          "seq 2 blk.40 K ring must be copied verbatim");
    check(std::memcmp(eng.bufs_[3].p, b40_v_0, kRingBytes) == 0,
          "seq 2 blk.40 V ring must be copied verbatim");

    // 4. Direct swap_kv_slabs(1, 3) and copy_kv_prefix_from_seq(3, 4, kPos) skip blk.40
    void* const orig_seq3_b40_k = eng.seqs_[3].bufs[2].p;
    b1_vmm::swap_kv_slabs(&eng, 1, 3, /*unmap_target_first=*/true);
    eng.hold(3);
    check(eng.bufs_[2].p == orig_seq3_b40_k, "direct swap_kv_slabs must skip blk.40 per==0");
    b1_vmm::copy_kv_prefix_from_seq(&eng, 3, 4, kPos);
    eng.hold(4);
    check(eng.kv_rows_ == kPos, "seq 4 kv_rows must reach 524288");

    b1_vmm::release_engine(&eng);
    std::printf("ALL_BLK40_VMM_LEASE_CHECKS_PASSED\n");
    return 0;
}
"""


class TestBlk40RingAndVmmLease(unittest.TestCase):
    def test_vmm_lease_host_cpp_with_blk40_ring_at_512k(self) -> None:
        self.assertTrue(LEASE_HPP.exists(), f"Missing {LEASE_HPP}")
        with tempfile.TemporaryDirectory(prefix="herd_blk40_vmm_") as td:
            inc = Path(td) / "mock_inc"
            (inc / "herd").mkdir(parents=True)
            (inc / "herd" / "env.hpp").write_text(MOCK_ENV_HPP, encoding="utf-8")
            (inc / "runtime.hpp").write_text(MOCK_RUNTIME_HPP, encoding="utf-8")
            (inc / "engine.hpp").write_text(MOCK_ENGINE_HPP, encoding="utf-8")
            (inc / "qwen4.hpp").write_text(MOCK_QWEN4_HPP, encoding="utf-8")
            (inc / "qwen35.hpp").write_text(MOCK_QWEN35_HPP, encoding="utf-8")

            cpp = Path(td) / "blk40_vmm_harness.cpp"
            exe = Path(td) / "blk40_vmm_harness"
            cpp.write_text(BLK40_VMM_HARNESS_CPP, encoding="utf-8")

            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    f"-I{inc}",
                    f"-I{LEASE_HPP.parent}",
                    str(cpp),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"blk.40 VMM harness compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(
                run.returncode,
                0,
                f"blk.40 VMM harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL_BLK40_VMM_LEASE_CHECKS_PASSED", run.stdout)

    def test_ring_window_math_and_rope_unmasked_pos_vs_masked_slot(self) -> None:
        for R in (1024, 8192):
            mask = R - 1
            test_positions = [0, 1, R - 1, R, R + 1, 2 * R + 37, 524288, 1048575]
            for pos in test_positions:
                k_lo = max(0, pos + 1 - R)
                n_vis = min(pos + 1, R)
                self.assertGreaterEqual(n_vis, 1)
                self.assertLessEqual(n_vis, R)
                self.assertEqual(k_lo + n_vis - 1, pos)

                # First and last physical slots
                first_phys = (k_lo + 0) & mask
                last_phys = (k_lo + n_vis - 1) & mask
                self.assertEqual(last_phys, pos & mask)
                if pos + 1 >= R:
                    self.assertEqual(first_phys, (pos + 1) & mask)
                else:
                    self.assertEqual(first_phys, 0)

                # Verify bijection over all n_vis physical slots (no duplicate physical slot in window)
                slots = [(k_lo + i) & mask for i in range(n_vis)]
                self.assertEqual(len(set(slots)), n_vis)

            # RoPE unmasked absolute pos vs masked KV slot:
            # Token at pos_old = 5 and token at pos_new = R + 5 share physical slot 5,
            # but RoPE MUST use unmasked absolute position so their phases differ.
            theta = 1e-4
            pos_old = 5
            pos_new = R + 5
            self.assertEqual(pos_old & mask, pos_new & mask)
            rope_old = (math.cos(pos_old * theta), math.sin(pos_old * theta))
            rope_new = (math.cos(pos_new * theta), math.sin(pos_new * theta))
            self.assertGreater(
                abs(rope_old[0] - rope_new[0]) + abs(rope_old[1] - rope_new[1]),
                1e-2,
                "RoPE must use unmasked absolute pos rather than masked ring slot",
            )

    def test_q4store_prefill_tail_truncation_when_n_gt_ring(self) -> None:
        R = 8192
        mask = R - 1
        # CCT cases: (pos0, n) covering n < R, n == R, n > R with aligned and unaligned pos0
        for pos0, n in ((0, 512), (0, R), (0, R + 3700), (5000, R + 4096), (20000, 3 * R + 13)):
            # Reference: sequential token-by-token store
            ref_ring = [-1] * R
            for t in range(pos0, pos0 + n):
                ref_ring[t & mask] = t

            # Truncated prefill store: only write tail [pos0 + skip, pos0 + n)
            skip = max(0, n - R)
            trunc_ring = [-1] * R
            for t in range(pos0 + skip, pos0 + n):
                trunc_ring[t & mask] = t

            self.assertEqual(
                trunc_ring,
                ref_ring,
                f"q4store prefill tail truncation mismatch for pos0={pos0}, n={n}, R={R}",
            )

    def test_q4save_q4load_ring_wrap_and_zero_pad(self) -> None:
        R = 1024
        mask = R - 1

        def sim_save(ring: list[int], total_pos: int, first: int, n: int) -> list[int]:
            """Save logical rows [first, first + n) from ring; evicted rows < (total_pos - R) zero-pad."""
            valid_lo = max(0, total_pos - R)
            out: list[int] = []
            for p in range(first, first + n):
                if p < valid_lo or p >= total_pos:
                    out.append(0)
                else:
                    out.append(ring[p & mask])
            return out

        def sim_load(archive: list[int], src_off: int, dst_first: int, n: int) -> list[int]:
            """Load n rows into a fresh ring at [dst_first, dst_first + n), truncating to last R rows and zero-padding unused slots."""
            ring = [0] * R
            skip = max(0, n - R)
            for i in range(skip, n):
                ring[(dst_first + i) & mask] = archive[src_off + i]
            return ring

        # Populate ring up to total_pos = 2500 (wrapped >2x; valid logical rows [1476, 2500))
        total_pos = 2500
        ring = [0] * R
        for p in range(total_pos):
            ring[p & mask] = p + 1  # non-zero logical sentinel

        # Case A: Save wrapped window [1800, 2500) (crosses physical boundary 2048)
        saved_wrap = sim_save(ring, total_pos, first=1800, n=700)
        self.assertEqual(saved_wrap[0], 1801)
        self.assertEqual(saved_wrap[-1], 2500)
        loaded_wrap = sim_load(saved_wrap, src_off=0, dst_first=1800, n=700)
        for p in range(1800, 2500):
            self.assertEqual(loaded_wrap[p & mask], p + 1)
        # Unused slots outside [1800, 2500) must remain zero-padded
        for p in range(2500, 1800 + R):
            self.assertEqual(loaded_wrap[p & mask], 0)

        # Case B: Save full [0, 2500) where n > R: evicted rows [0, 1476) zero-padded,
        # live tail [1476, 2500) preserved; reload into fresh ring matches original ring bit-for-bit.
        saved_full = sim_save(ring, total_pos, first=0, n=total_pos)
        self.assertEqual(saved_full[: total_pos - R], [0] * (total_pos - R))
        self.assertEqual(saved_full[total_pos - R :], [p + 1 for p in range(total_pos - R, total_pos)])
        loaded_full = sim_load(saved_full, src_off=0, dst_first=0, n=total_pos)
        self.assertEqual(loaded_full, ring)


    def test_blk40_ring_bypasses_bfla_hachi_and_clamps_batch_graph(self) -> None:
        raw = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)

        # 1. qwen_attention must guard blk.40 via q4_blk40_ring_rows(...) > 0, never dead a.visit.window > 0
        qa_idx = clean.find("Status qwen_attention(")
        self.assertGreater(qa_idx, 0, "Expected Status qwen_attention() in seams_cuda.cpp")
        qa_body = clean[qa_idx : qa_idx + 1200]
        self.assertIn(
            "q4_blk40_ring_rows(",
            qa_body,
            "qwen_attention must guard blk.40 using q4_blk40_ring_rows(...) > 0",
        )
        self.assertNotIn(
            "a.visit.window > 0",
            qa_body,
            "Dead guard a.visit.window > 0 must not remain in qwen_attention()",
        )

        # 2. q4apply must gate record_obs and provider_attention on blk40_ring == 0
        apply_fns = extract_function_bodies(raw, r"q4apply")
        self.assertEqual(len(apply_fns), 1, "Expected q4apply() in seams_cuda.cpp")
        apply_body = apply_fns[0][1]
        self.assertRegex(
            apply_body,
            r"if\s*\([^\n]*blk40_ring\s*==\s*0[^\n]*extensions_active\s*\(\s*\)",
            "q4apply must gate record_obs/provider_attention on blk40_ring == 0",
        )
        self.assertIn("blk40_win", apply_body, "q4apply must pass blk40_win to prefill/decode")

        # 3. q4_batch_graph must clamp launch_room via eff_launch_room before updating max_room
        bg_idx = clean.find("bool batch_graph(")
        if bg_idx < 0:
            bg_idx = clean.find("eff_launch_room")
        self.assertGreater(bg_idx, 0, "Expected batch_graph with eff_launch_room in seams_cuda.cpp")
        bg_slice = clean[bg_idx : bg_idx + 4500]
        self.assertIn("eff_launch_room", bg_slice, "batch_graph must compute clamped eff_launch_room")
        self.assertIn(
            "std::max(max_room, eff_launch_room)",
            bg_slice,
            "batch_graph must update max_room using clamped eff_launch_room",
        )

        # 4. q4alloc must reserve batched_saw so 4-slot dense SAW4 stays on batch-graph fastpath
        alloc_fns = extract_function_bodies(raw, r"q4alloc")
        self.assertEqual(len(alloc_fns), 1)
        self.assertIn("batched_saw", alloc_fns[0][1], "q4alloc must include batched_saw in score_floats_")

    def test_attend_prefill_half_gemm_supports_ring_and_wrap_chunking(self) -> None:
        ov_raw = ATTN_OVERHAUL_HIP.read_text(encoding="utf-8")
        ov_clean = strip_cpp_comments(ov_raw)
        pf_idx = ov_clean.find("void attend_prefill_turbo3(")
        self.assertGreater(pf_idx, 0, "Expected void attend_prefill_turbo3() in attention_overhaul.hip")
        pf_body = ov_clean[pf_idx : pf_idx + 9000]

        self.assertIn(
            "(!ring || is_saw4)",
            pf_body,
            "attend_prefill_turbo3 half_gemm fastpath must accept ring > 0 for SAW4",
        )
        self.assertIn(
            "ring - rows + 1",
            pf_body,
            "attend_prefill_turbo3 must cap eff_win to ring - rows + 1 to prevent causal overwrite",
        )
        self.assertIn(
            "phys_key0",
            pf_body,
            "attend_prefill_turbo3 half_gemm must gather using wrapped phys_key0",
        )
        self.assertIn(
            "ring_contig",
            pf_body,
            "attend_prefill_turbo3 half_gemm must split chunks at physical wrap boundary ring_contig",
        )

    def test_ring_prefill_chunk_wrap_parity_and_causal_no_overwrite(self) -> None:
        import math
        import random

        rng = random.Random(20261230)
        R = 256
        W = R // 2  # 128, matches q4_blk40_window_rows = r >> 1
        D = 16
        total = 3 * R + 73  # crosses 3 full ring wraps
        # Random Q, K, V for all logical tokens [0, total)
        Q = [[rng.gauss(0.0, 0.4) for _ in range(D)] for _ in range(total)]
        K = [[rng.gauss(0.0, 0.4) for _ in range(D)] for _ in range(total)]
        V = [[rng.gauss(0.0, 0.4) for _ in range(D)] for _ in range(total)]
        scale = 1.0 / math.sqrt(D)

        # Simulate chunked prefill writing into R-slot ring then running ring-wrapped half_gemm online softmax
        ring_K: list[list[float] | None] = [None] * R
        ring_V: list[list[float] | None] = [None] * R
        ring_pos = [-1] * R
        chunk_sizes = [64, 97, 128, 37, 111]
        pos = 0
        ci = 0
        while pos < total:
            rows = min(chunk_sizes[ci % len(chunk_sizes)], total - pos)
            ci += 1
            # 1. q4store writes [pos, pos + rows) into ring via & (R - 1)
            for t in range(rows):
                p = pos + t
                slot = p & (R - 1)
                ring_K[slot] = K[p]
                ring_V[slot] = V[p]
                ring_pos[slot] = p

            # 2. attend_prefill_turbo3 half_gemm chunking with causal eff_win and wrap split
            max_causal_win = (R - rows + 1) if rows < R else 1
            eff_win = min(W, max_causal_win)
            self.assertEqual(eff_win, W, f"rows={rows} <= R/2 must preserve full W={W}")
            aligned_block = 48
            c_step = 32
            first = 0
            while first < rows:
                c = min(c_step, rows - first)
                p0 = pos + first
                lo = (p0 - eff_win + 1) if p0 >= eff_win else 0
                n = (p0 + c) - lo
                # Online softmax accumulators per query in [0, c)
                top = [-math.inf] * c
                denom = [0.0] * c
                og = [[0.0] * D for _ in range(c)]
                k0 = 0
                covered: list[int] = []
                while k0 < n:
                    key0 = lo + k0
                    phys_key0 = key0 % R
                    ring_contig = R - phys_key0
                    m = min(aligned_block, n - k0, ring_contig)
                    self.assertGreaterEqual(m, 1)
                    self.assertLessEqual(phys_key0 + m, R)
                    # Verify every gathered physical row still holds its exact logical key (zero future overwrite!)
                    for j in range(m):
                        self.assertEqual(
                            ring_pos[phys_key0 + j],
                            key0 + j,
                            f"Causal overwrite at pos={pos}, rows={rows}, key={key0 + j}, phys={phys_key0 + j}",
                        )
                        covered.append(key0 + j)
                    for t_local in range(c):
                        p = pos + first + t_local
                        r_lo = (p - eff_win + 1) if p >= eff_win else 0
                        r_end = p
                        j0 = max(0, r_lo - key0)
                        j1 = min(m, r_end - key0 + 1)
                        scores = []
                        mx = -math.inf
                        for j in range(m):
                            if j0 <= j < j1:
                                kv = ring_K[phys_key0 + j]
                                assert kv is not None
                                s_val = sum(Q[p][d] * kv[d] for d in range(D)) * scale
                                scores.append(s_val)
                                if s_val > mx:
                                    mx = s_val
                            else:
                                scores.append(-math.inf)
                        before = -math.inf if k0 == 0 else top[t_local]
                        now = max(before, mx)
                        f = 1.0 if mx == -math.inf else math.exp(before - now)
                        if k0 > 0 and f != 1.0:
                            og[t_local] = [x * f for x in og[t_local]]
                        s_sum = 0.0
                        for j in range(m):
                            if j0 <= j < j1:
                                w = math.exp(scores[j] - now)
                                s_sum += w
                                vv = ring_V[phys_key0 + j]
                                assert vv is not None
                                for d in range(D):
                                    og[t_local][d] += w * vv[d]
                        top[t_local] = now
                        denom[t_local] = (0.0 if k0 == 0 else denom[t_local] * f) + s_sum
                    k0 += m
                self.assertEqual(covered, list(range(lo, p0 + c)))
                # Compare every query against exact linear sliding-window reference
                for t_local in range(c):
                    p = pos + first + t_local
                    out_ring = [x / denom[t_local] for x in og[t_local]]
                    r_lo = (p - W + 1) if p >= W else 0
                    logits = [sum(Q[p][d] * K[k][d] for d in range(D)) * scale for k in range(r_lo, p + 1)]
                    m_ref = max(logits)
                    ws = [math.exp(x - m_ref) for x in logits]
                    s_ref = sum(ws)
                    out_ref = [
                        sum(ws[idx] * V[r_lo + idx][d] for idx in range(len(ws))) / s_ref
                        for d in range(D)
                    ]
                    max_err = max(abs(a - b) for a, b in zip(out_ring, out_ref))
                    self.assertLess(max_err, 1e-6, f"Ring prefill parity drift {max_err} at pos={p}")
                first += c
            pos += rows


    def test_blk40_zeros_idx_block_and_hooks_idx_store_pool(self) -> None:
        raw = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)

        # 1. q4alloc blk40_ring branch must zero b.idx_block so upstream Qwen4::block_rows skips idx_store_pool
        alloc_fns = extract_function_bodies(raw, r"q4alloc")
        self.assertEqual(len(alloc_fns), 1)
        alloc_body = alloc_fns[0][1]
        ring_idx = alloc_body.find("if (blk40_ring > 0)")
        self.assertGreater(ring_idx, 0, "Expected blk40_ring > 0 branch in q4alloc")
        ring_branch = alloc_body[ring_idx : ring_idx + 700]
        self.assertIn("b.idx_block = 0;", ring_branch, "q4alloc must set b.idx_block = 0 for blk.40 ring KV")
        self.assertIn("b.idx_raw_ring = nullptr;", ring_branch)
        self.assertIn("b.idx_pool = nullptr;", ring_branch)

        # 2. Defense-in-depth Qwen4::idx_store_pool seam hook must guard null/zero idx_block and dispatch quant
        self.assertIn(
            "_ZN6strata4poly5Qwen414idx_store_poolERNS1_5BlockEli",
            clean,
            "register_seams must hook Qwen4::idx_store_pool",
        )
        hook_idx = clean.find("void q4_idx_store_pool_hook(")
        self.assertGreater(hook_idx, 0, "Expected q4_idx_store_pool_hook in seams_cuda.cpp")
        hook_body = clean[hook_idx : hook_idx + 900]
        self.assertIn("!b.idx_raw_ring || !b.idx_pool", hook_body)
        self.assertIn("q4_idx_store_pool_quant(", hook_body)

        # 3. herd_q4_drw2_prep_pair must gate HachiWare check on blk40_ring == 0
        drw2_idx = clean.find("herd_q4_drw2_prep_pair(")
        self.assertGreater(drw2_idx, 0)
        drw2_slice = clean[drw2_idx : drw2_idx + 3500]
        self.assertIn("if (blk40_ring == 0 && providers[1]", drw2_slice)


    def test_split_pp_u3_compact_stage_reclaims_unused_staging_buffer(self) -> None:
        gm_raw = load_grouped_moe_seams_sources(GROUPED_MOE_SEAMS_CPP)
        gm_clean = strip_cpp_comments(gm_raw)
        idx = gm_clean.find("split-PP U3 compact stage")
        self.assertGreater(idx, 0, "Expected split-PP U3 compact stage slimming in grouped-moe/src/seams.cpp")
        win = gm_clean[max(0, idx - 800) : idx + 400]
        self.assertIn("so.stage_mib = 1;", win)
        self.assertIn("HERD_MUSA_U3_EXPERTS", win)
        self.assertIn("total_b <= (size_t(18) << 30)", win)
        self.assertIn("MusaWeightUpload", win)


if __name__ == "__main__":
    unittest.main(verbosity=2)
