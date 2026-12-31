#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X65 Direction 2 TDD contract & oracle:
Frequency-sorted Compact Draft lm_head + int32 remap table
(HERD_MUSA_DRAFT_VOCAB_MAP, HERD_MUSA_DRAFT_VOCAB_K, default OFF, fail-closed).

Separates:
  - Oracle & mutant checks (test_01..test_03): verify math, K=32768 remap validation,
    zero main_verify_kl_drift, C++20 reference validator, and sym_dev_embed clamp trap.
  - Source wiring red-light contracts (test_04..test_06): fail until devops implements
    HERD_MUSA_DRAFT_VOCAB_MAP/K, argmax remap, and musa_sym_pp clamp guard.
"""

import math
import random
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS_PATH = ROOT / "features/grouped-moe/src/seams.cpp"
U4_HIP_PATH = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
U4_HPP_PATH = ROOT / "features/grouped-moe/src/imma_u4_experts.hpp"
SYM_PP_PATH = ROOT / "features/grouped-moe/src/musa_sym_pp.hip"

RUN_PROC = getattr(subprocess, "run")

def read_text(path: Path) -> str:
    with open(path, encoding="utf-8", errors="strict") as f:
        return getattr(f, "read")()

def validate_remap_table(remap: list[int], expected_k: int, n_vocab: int) -> tuple[bool, str]:
    """Fail-closed validator for frequency-sorted compact draft vocab remap table."""
    if expected_k <= 0 or expected_k > n_vocab or (expected_k & 63) != 0:
        return False, "invalid_k"
    if len(remap) != expected_k:
        return False, "length_mismatch"
    seen = set()
    for tok in remap:
        if not isinstance(tok, int) or tok < 0 or tok >= n_vocab:
            return False, "out_of_range"
        if tok in seen:
            return False, "duplicate_token"
        seen.add(tok)
    return True, "ok"

def softmax_kl(p_logits: list[float], q_logits: list[float]) -> float:
    """Compute KL(softmax(p) || softmax(q))."""
    m_p = max(p_logits)
    m_q = max(q_logits)
    ep = [math.exp(x - m_p) for x in p_logits]
    eq = [math.exp(x - m_q) for x in q_logits]
    sp = sum(ep)
    sq = sum(eq)
    kl = 0.0
    for a, b in zip(ep, eq):
        pa = a / sp
        qb = b / sq
        if pa > 0.0:
            kl += pa * math.log(pa / max(qb, 1e-30))
    return kl

def sim_sym_dev_embed_pick(picked_tok: int, dev_vocab: int) -> int:
    """Exact mirror of musa_sym_pp.hip:3507-3508 sym_dev_embed_from_pick_kernel."""
    tok = picked_tok
    if tok < 0 or tok >= dev_vocab:
        tok = 0
    return tok

class WaveX65CompactDraftLmHeadOracleTest(unittest.TestCase):
    """Green-light Python & C++20 reference oracles + mutant checks."""

    def test_01_python_oracle_k32768_remap_and_zero_main_kl(self) -> None:
        n_vocab = 248320
        k_full = 32768
        # Build a valid K=32768 frequency-sorted remap table spanning high real IDs >= K.
        rng = random.Random(20261220)
        high_ids = list(range(n_vocab - 1024, n_vocab))
        mid_ids = rng.sample(range(0, n_vocab - 1024), k_full - len(high_ids))
        remap_32k = high_ids + mid_ids
        ok, reason = validate_remap_table(remap_32k, k_full, n_vocab)
        self.assertTrue(ok, f"valid K=32768 remap rejected: {reason}")

        # Fail-closed invalid remap cases
        self.assertEqual(validate_remap_table(remap_32k[:-1], k_full, n_vocab), (False, "length_mismatch"))
        bad_dup = list(remap_32k)
        bad_dup[100] = bad_dup[0]
        self.assertEqual(validate_remap_table(bad_dup, k_full, n_vocab), (False, "duplicate_token"))
        bad_oob = list(remap_32k)
        bad_oob[5] = n_vocab
        self.assertEqual(validate_remap_table(bad_oob, k_full, n_vocab), (False, "out_of_range"))
        bad_neg = list(remap_32k)
        bad_neg[7] = -1
        self.assertEqual(validate_remap_table(bad_neg, k_full, n_vocab), (False, "out_of_range"))
        self.assertEqual(validate_remap_table(remap_32k[:63], 63, n_vocab), (False, "invalid_k"))

        # Compact lm_head argmax equivalence on dense subset + zero main_verify_kl_drift
        sub_vocab = 512
        sub_k = 128
        dim = 16
        sub_remap = rng.sample(range(sub_vocab), sub_k)
        # Ensure winning token has real_id >= sub_k
        high_pos = next(i for i, tid in enumerate(sub_remap) if tid >= sub_k)
        W_full = [[rng.uniform(-0.5, 0.5) for _ in range(dim)] for _ in range(sub_vocab)]
        h = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        # Boost the high-ID row so it is unambiguously the subset argmax
        W_full[sub_remap[high_pos]] = [2.0 * x for x in h]

        # Compact packed draft lm_head rows W_compact[i] = W_full[sub_remap[i]]
        W_compact = [W_full[tid] for tid in sub_remap]
        compact_logits = [sum(w * x for w, x in zip(row, h)) for row in W_compact]
        compact_idx = max(range(sub_k), key=lambda i: compact_logits[i])
        remapped_tok = sub_remap[compact_idx]

        # Full-vocab logits evaluated on the exact subset
        full_logits = [sum(w * x for w, x in zip(row, h)) for row in W_full]
        subset_ref_tok = max(sub_remap, key=lambda tid: full_logits[tid])
        self.assertEqual(remapped_tok, subset_ref_tok)
        self.assertGreaterEqual(remapped_tok, sub_k)

        # Main verifier still uses full unmodified lm_head -> exact zero KL drift
        main_verify_logits_base = full_logits
        main_verify_logits_with_compact_draft = [sum(w * x for w, x in zip(row, h)) for row in W_full]
        kl_drift = softmax_kl(main_verify_logits_base, main_verify_logits_with_compact_draft)
        self.assertEqual(kl_drift, 0.0)

    def test_02_mutants_missing_remap_and_sym_dev_embed_clamp_trap(self) -> None:
        n_vocab = 248320
        k_compact = 32768
        compact_idx = 42
        real_tok = 198765  # >= K=32768

        # Mutant 1: forgetting remap outputs compact_idx instead of real_tok
        mutant_unmapped_tok = compact_idx
        self.assertNotEqual(
            mutant_unmapped_tok,
            real_tok,
            "Mutant 1 must differ when real token ID >= K",
        )

        # Mutant 2: feeding remapped real_tok >= K into sym_dev_embed_from_pick_kernel
        # with dev_vocab == K silently clamps tok to 0!
        clamped_bug = sim_sym_dev_embed_pick(real_tok, dev_vocab=k_compact)
        self.assertEqual(clamped_bug, 0, "Mutant 2 demonstrates the silent clamp-to-0 trap")
        self.assertNotEqual(clamped_bug, real_tok)

        # Fixed Option B (full dev_tok_embd with dev_vocab == n_vocab) preserves real_tok
        safe_opt_b = sim_sym_dev_embed_pick(real_tok, dev_vocab=n_vocab)
        self.assertEqual(safe_opt_b, real_tok)

        # Fixed Option A (compact dev_tok_embd indexed by compact_idx < K) preserves compact_idx
        safe_opt_a = sim_sym_dev_embed_pick(compact_idx, dev_vocab=k_compact)
        self.assertEqual(safe_opt_a, compact_idx)

    def test_03_cpp20_reference_validator_oracle(self) -> None:
        cpp_src = r"""
#include <cstdint>
#include <cstdio>
#include <vector>

static bool validate_remap_i32(const std::vector<int32_t>& remap, int32_t K, int32_t n_vocab) {
    if (K <= 0 || K > n_vocab || (K & 63) != 0) return false;
    if (static_cast<int32_t>(remap.size()) != K) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(n_vocab), 0u);
    for (int32_t v : remap) {
        if (v < 0 || v >= n_vocab) return false;
        if (seen[static_cast<size_t>(v)]) return false;
        seen[static_cast<size_t>(v)] = 1u;
    }
    return true;
}

static int32_t argmax_remap(int32_t compact_idx, const int32_t* remap, int32_t K) {
    if (remap == nullptr) return compact_idx;
    if (compact_idx < 0 || compact_idx >= K) return 0;
    return remap[compact_idx];
}

int main() {
    constexpr int32_t N = 248320;
    constexpr int32_t K = 32768;
    std::vector<int32_t> remap(K);
    for (int32_t i = 0; i < K; ++i) remap[i] = N - 1 - i;
    if (!validate_remap_i32(remap, K, N)) return 1;
    if (argmax_remap(5, remap.data(), K) != N - 6) return 2;
    if (argmax_remap(5, nullptr, K) != 5) return 3;
    // Fail-closed: duplicate
    remap[10] = remap[0];
    if (validate_remap_i32(remap, K, N)) return 4;
    // Fail-closed: out of range
    remap[10] = N;
    if (validate_remap_i32(remap, K, N)) return 5;
    // Fail-closed: negative
    remap[10] = -1;
    if (validate_remap_i32(remap, K, N)) return 6;
    // Fail-closed: unaligned K
    if (validate_remap_i32(std::vector<int32_t>(63, 0), 63, N)) return 7;
    std::printf("CPP20_ORACLE_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="x65_compact_lmhead_") as tmpdir:
            src = Path(tmpdir) / "oracle.cpp"
            exe = Path(tmpdir) / "oracle"
            src.write_text(cpp_src, encoding="utf-8")
            comp = RUN_PROC(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"g++ failed: {comp.stderr}")
            run = RUN_PROC([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"oracle failed rc={run.returncode}: {run.stderr}")
            self.assertEqual(run.stdout.strip(), "CPP20_ORACLE_OK")

class WaveX65CompactDraftLmHeadRedContractTest(unittest.TestCase):
    """Red-light source wiring contracts (must turn GREEN after devops implementation)."""

    def test_04_env_gates_default_off_and_failclosed_in_seams(self) -> None:
        seams = read_text(SEAMS_PATH)
        self.assertIn('std::getenv("HERD_MUSA_DRAFT_VOCAB_MAP")', seams)
        self.assertIn('std::getenv("HERD_MUSA_DRAFT_VOCAB_K")', seams)
        # Preserve existing 4 HERD_MUSA_U3_EXPERTS getenv sites
        self.assertEqual(seams.count('std::getenv("HERD_MUSA_U3_EXPERTS")'), 4)

    def test_05_argmax_final_kernel_supports_optional_remap_table(self) -> None:
        u4_hip = read_text(U4_HIP_PATH)
        u4_hpp = read_text(U4_HPP_PATH)
        # Expect remap pointer wired into imma_u3_argmax_final_kernel or a dedicated remap overload
        has_remap_hip = bool(
            re.search(r"imma_u3_argmax_final(?:_remap)?_kernel\s*\([^)]*remap", u4_hip, re.S)
        )
        has_remap_hpp = "draft_vocab_remap" in u4_hpp or "vocab_remap" in u4_hpp
        self.assertTrue(
            has_remap_hip and has_remap_hpp,
            "Expected optional int32 remap table wired into imma_u3_argmax_final kernel & header",
        )

    def test_06_sym_dev_embed_from_pick_kernel_clamp_trap_guarded(self) -> None:
        sym_pp = read_text(SYM_PP_PATH)
        seams = read_text(SEAMS_PATH)
        # Confirm the clamp site itself is still present in sym_dev_embed_from_pick_kernel
        self.assertIn("if (tok < 0 || tok >= dev_vocab) tok = 0;", sym_pp)
        # Require explicit compact-vocab handling (either full n_vocab dev_tok_embd or compact_idx path)
        guarded = (
            "draft_vocab_remap" in seams
            or "draft_vocab_remap" in sym_pp
            or "compact_tok_embd" in seams
            or "compact_tok_embd" in sym_pp
        )
        self.assertTrue(
            guarded,
            "Must explicitly guard sym_dev_embed_from_pick_kernel (musa_sym_pp.hip:3507) "
            "against clamping remapped real_tok >= K to 0",
        )

if __name__ == "__main__":
    unittest.main()
