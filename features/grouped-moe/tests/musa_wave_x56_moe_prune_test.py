#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
MoE Dynamic Expert Pruning (`HERD_MUSA_MOE_TOPK` & `HERD_MUSA_MOE_PROB_THRESH`).

Targets audited (read-only):
  features/grouped-moe/src/imma_u4_experts.hip
    - imma_u4_route_top8_batch_kernel (~L5567)
    - imma_u4_route_top8_and_compact_dedup_kernel (~L5688)
    - INLINE_TOP8 route write site (~L5924)
    - Downstream U4/U3 dedup, non-dedup, and zerosync_combine consumers
  features/grouped-moe/src/seams.cpp
    - can_inline_route (~L3373-3379) & n_used_ == 8 contract

Contract requirements:
  R1_STATIC_PRUNE_CONTRACT      : Env vars HERD_MUSA_MOE_TOPK (default 8) and
                                  HERD_MUSA_MOE_PROB_THRESH (default 0.0f) parsed;
                                  pruning keeps n_used_ == 8, always keeps rank == 0,
                                  writes d_ids = -1 / d_wts = 0.0f for pruned slots,
                                  and renormalizes surviving weights.
  R2_DOWNSTREAM_EID_SAFETY      : Every U4/U3 dedup, combine, and non-dedup kernel
                                  consuming d_ids safely skips eid < 0.
  R3_CPP20_ORACLE               : Standalone C++20 oracle verifies uniform, single-peak,
                                  extreme high threshold (0.99), and K in {8, 6, 5, 4}:
                                  weight sum == 1.0, finite (no NaN/Inf), rank 0 kept,
                                  and pruned slots have eid == -1, wt == 0.0f.
  R4_ADVERSARIAL_MUTANTS        : 8 single-fault mutants must all be killed.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_u4_experts.hip")
SEAMS_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "seams.cpp")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_pos, len(s)
    quote: Optional[str] = None
    while i < n:
        ch = s[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_kernel_body(src: str, name: str) -> Tuple[int, str]:
    """Return (1-based start line, kernel body) for `name` definition."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", src):
        lp = src.find("(", m.start())
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        mb = re.match(r"^\s*\{", src[rp + 1 :])
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        line_no = src.count("\n", 0, m.start()) + 1
        return line_no, src[lb : rb + 1]
    raise AssertionError(f"Kernel definition not found: {name}")


ORACLE_CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

struct RouteOut {
    std::array<int32_t, 8> ids;
    std::array<float, 8> wts;
};

static RouteOut reference_route_and_prune(
    const std::array<float, 8>& top_vals,
    const std::array<int32_t, 8>& top_ids,
    int raw_max_k,
    float raw_prob_thresh) {
    const int max_k = std::clamp(raw_max_k, 1, 8);
    const float thresh = (raw_prob_thresh > 0.0f) ? raw_prob_thresh : 0.0f;

    std::array<float, 8> e{};
    for (int i = 0; i < 8; ++i) {
        e[i] = std::exp(top_vals[i] - top_vals[0]);
    }
    const float sum = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
    const float denom = std::max(sum, 6.103515625e-5f);

    std::array<float, 8> base_w{};
    for (int i = 0; i < 8; ++i) {
        base_w[i] = e[i] / denom;
    }

    RouteOut out{};
    std::array<float, 8> kept_e{};
    std::array<bool, 8> kept{};
    for (int i = 0; i < 8; ++i) {
        const bool keep = (i == 0) || (i < max_k && base_w[i] >= thresh);
        kept[i] = keep;
        kept_e[i] = keep ? e[i] : 0.0f;
    }

    const float kept_sum =
        ((kept_e[0] + kept_e[1]) + (kept_e[2] + kept_e[3])) +
        ((kept_e[4] + kept_e[5]) + (kept_e[6] + kept_e[7]));
    const float kept_denom = std::max(kept_sum, 6.103515625e-5f);

    for (int i = 0; i < 8; ++i) {
        if (kept[i]) {
            out.ids[i] = top_ids[i];
            out.wts[i] = kept_e[i] / kept_denom;
        } else {
            out.ids[i] = -1;
            out.wts[i] = 0.0f;
        }
    }
    return out;
}

static bool check_invariants(const RouteOut& out, int max_k, float thresh, const char* tag) {
    if (out.ids[0] < 0) {
        std::fprintf(stderr, "FAIL[%s]: rank 0 was pruned (ids[0]=%d)\n", tag, out.ids[0]);
        return false;
    }
    float sum = 0.0f;
    int active = 0;
    for (int i = 0; i < 8; ++i) {
        if (!std::isfinite(out.wts[i])) {
            std::fprintf(stderr, "FAIL[%s]: non-finite weight at slot %d\n", tag, i);
            return false;
        }
        if (out.ids[i] < 0) {
            if (out.ids[i] != -1 || out.wts[i] != 0.0f) {
                std::fprintf(stderr, "FAIL[%s]: bad pruned slot %d (id=%d wt=%g)\n", tag, i, out.ids[i], out.wts[i]);
                return false;
            }
        } else {
            if (i >= max_k) {
                std::fprintf(stderr, "FAIL[%s]: slot %d >= max_k %d not pruned\n", tag, i, max_k);
                return false;
            }
            if (out.wts[i] < 0.0f) {
                std::fprintf(stderr, "FAIL[%s]: negative weight at slot %d\n", tag, i);
                return false;
            }
            sum += out.wts[i];
            ++active;
        }
    }
    if (active < 1 || active > max_k) {
        std::fprintf(stderr, "FAIL[%s]: active=%d outside [1, %d]\n", tag, active, max_k);
        return false;
    }
    if (std::fabs(sum - 1.0f) > 1e-5f) {
        std::fprintf(stderr, "FAIL[%s]: weight sum=%g != 1.0 (thresh=%g)\n", tag, sum, thresh);
        return false;
    }
    return true;
}

int main() {
    const std::array<int32_t, 8> ids{11, 23, 37, 41, 59, 61, 73, 89};
    const std::array<float, 8> uniform{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::array<float, 8> single_peak{10.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.1f, 0.0f};
    const std::array<float, 8> gentle_tail{3.0f, 2.6f, 2.2f, 1.8f, 1.2f, 0.6f, 0.0f, -0.8f};

    struct Case {
        const char* name;
        std::array<float, 8> vals;
        int max_k;
        float thresh;
        int expect_active;
    };

    const std::vector<Case> cases = {
        {"uniform_default_k8", uniform, 8, 0.0f, 8},
        {"uniform_k6", uniform, 6, 0.0f, 6},
        {"uniform_k5", uniform, 5, 0.0f, 5},
        {"uniform_k4", uniform, 4, 0.0f, 4},
        {"uniform_extreme_thresh_099", uniform, 8, 0.99f, 1},
        {"uniform_thresh_013", uniform, 8, 0.13f, 1},
        {"single_peak_default_k8", single_peak, 8, 0.0f, 8},
        {"single_peak_thresh_001", single_peak, 8, 0.01f, 1},
        {"single_peak_k6_t099", single_peak, 6, 0.99f, 1},
        {"gentle_tail_k6_t00", gentle_tail, 6, 0.0f, 6},
        {"gentle_tail_k5_t00", gentle_tail, 5, 0.0f, 5},
        {"gentle_tail_k4_t00", gentle_tail, 4, 0.0f, 4},
        {"gentle_tail_k8_t010", gentle_tail, 8, 0.10f, 4},
        {"clamp_k0_to_1", uniform, 0, 0.0f, 1},
    };

    for (const auto& c : cases) {
        const RouteOut out = reference_route_and_prune(c.vals, ids, c.max_k, c.thresh);
        const int clamped_k = std::clamp(c.max_k, 1, 8);
        if (!check_invariants(out, clamped_k, c.thresh, c.name)) return 1;
        int active = 0;
        for (int i = 0; i < 8; ++i) {
            if (out.ids[i] >= 0) ++active;
        }
        if (active != c.expect_active) {
            std::fprintf(stderr, "FAIL[%s]: active=%d expected=%d\n", c.name, active, c.expect_active);
            return 2;
        }
    }
    std::printf("ORACLE_OK %zu\n", cases.size());
    return 0;
}
"""


def eval_prune_python(
    top_vals: List[float],
    top_ids: List[int],
    raw_max_k: int,
    raw_prob_thresh: float,
    *,
    protect_rank0: bool = True,
    renormalize: bool = True,
    write_neg_one_id: bool = True,
    write_zero_wt: bool = True,
    use_ge_cutoff: bool = True,
    invert_thresh: bool = False,
    apply_thresh: bool = True,
    clamp_min_k1: bool = True,
) -> Tuple[List[int], List[float]]:
    import math

    max_k = min(max(raw_max_k, 1), 8) if clamp_min_k1 else min(raw_max_k, 8)
    thresh = max(raw_prob_thresh, 0.0)
    exps = [math.exp(v - top_vals[0]) for v in top_vals]
    denom = max(sum(exps), 6.103515625e-5)
    base_w = [e / denom for e in exps]

    kept: List[bool] = []
    for i in range(8):
        if protect_rank0 and i == 0:
            kept.append(True)
            continue
        k_ok = (i < max_k) if use_ge_cutoff else (i <= max_k)
        if not apply_thresh:
            t_ok = True
        elif invert_thresh:
            t_ok = base_w[i] <= thresh
        else:
            t_ok = base_w[i] >= thresh
        kept.append(k_ok and t_ok)

    kept_sum = sum(exps[i] for i in range(8) if kept[i])
    if renormalize:
        if kept_sum == 0.0:
            # Simulate NaN/0-denom failure when rank 0 is not protected
            kept_denom = 0.0
        else:
            kept_denom = max(kept_sum, 6.103515625e-5)
    else:
        kept_denom = denom

    out_ids: List[int] = []
    out_wts: List[float] = []
    for i in range(8):
        if kept[i]:
            out_ids.append(top_ids[i])
            out_wts.append(float("nan") if kept_denom == 0.0 else exps[i] / kept_denom)
        else:
            out_ids.append(-1 if write_neg_one_id else top_ids[i])
            out_wts.append(0.0 if write_zero_wt else base_w[i])
    return out_ids, out_wts


def check_prune_contract(
    ids: List[int], wts: List[float], raw_max_k: int, raw_thresh: float
) -> Optional[str]:
    import math

    max_k = min(max(raw_max_k, 1), 8)
    if ids[0] < 0:
        return f"rank 0 pruned (id={ids[0]})"
    wsum = 0.0
    for i in range(8):
        if not math.isfinite(wts[i]):
            return f"non-finite weight at slot {i}"
        if ids[i] < 0:
            if ids[i] != -1 or wts[i] != 0.0:
                return f"bad pruned slot {i} (id={ids[i]}, wt={wts[i]})"
        else:
            if i >= max_k:
                return f"slot {i} >= max_k {max_k} was not pruned"
            if raw_thresh > 0.0 and i > 0 and wts[i] < raw_thresh:
                return f"slot {i} weight {wts[i]:.4f} < thresh {raw_thresh:.4f} not pruned"
            wsum += wts[i]
    if abs(wsum - 1.0) > 1e-5:
        return f"weight sum {wsum:.6f} != 1.0"
    return None


class TestWaveX56MoePruneContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = read_text(HIP_PATH)
        cls.seams_src = read_text(SEAMS_PATH)

    # ------------------------------------------------------------------ R1 --
    def test_r1_env_vars_parsed(self) -> None:
        combined = self.hip_src + "\n" + self.seams_src
        self.assertIn("HERD_MUSA_MOE_TOPK", combined, "Missing HERD_MUSA_MOE_TOPK env var parsing")
        self.assertIn(
            "HERD_MUSA_MOE_PROB_THRESH",
            combined,
            "Missing HERD_MUSA_MOE_PROB_THRESH env var parsing",
        )

    def test_r1_batch_route_kernel_prunes_and_renormalizes(self) -> None:
        ln, body = extract_kernel_body(self.hip_src, "imma_u4_route_top8_batch_kernel")
        self.assertRegex(
            body,
            r"max_k|topk|HERD_MUSA_MOE_TOPK",
            f"imma_u4_route_top8_batch_kernel (L{ln}) lacks top-k pruning parameter",
        )
        self.assertRegex(
            body,
            r"prob_thresh|thresh|HERD_MUSA_MOE_PROB_THRESH",
            f"imma_u4_route_top8_batch_kernel (L{ln}) lacks probability threshold pruning",
        )
        self.assertRegex(
            body,
            r"tid\s*==\s*0|rank\s*==\s*0",
            f"imma_u4_route_top8_batch_kernel (L{ln}) must force-keep rank 0",
        )
        self.assertIn("-1", body, f"imma_u4_route_top8_batch_kernel (L{ln}) must write d_ids = -1")
        self.assertRegex(
            body,
            r"0\.0f",
            f"imma_u4_route_top8_batch_kernel (L{ln}) must write d_wts = 0.0f for pruned slots",
        )

    def test_r1_compact_dedup_route_kernel_prunes_and_renormalizes(self) -> None:
        ln, body = extract_kernel_body(self.hip_src, "imma_u4_route_top8_and_compact_dedup_kernel")
        self.assertRegex(
            body,
            r"max_k|topk|HERD_MUSA_MOE_TOPK",
            f"imma_u4_route_top8_and_compact_dedup_kernel (L{ln}) lacks top-k pruning parameter",
        )
        self.assertRegex(
            body,
            r"prob_thresh|thresh|HERD_MUSA_MOE_PROB_THRESH",
            f"imma_u4_route_top8_and_compact_dedup_kernel (L{ln}) lacks probability threshold pruning",
        )
        self.assertRegex(
            body,
            r"tid\s*==\s*0|rank\s*==\s*0",
            f"imma_u4_route_top8_and_compact_dedup_kernel (L{ln}) must force-keep rank 0",
        )

    def test_r1_inline_route_respects_pruning_or_bypasses(self) -> None:
        # If pruning is active, either INLINE_TOP8 writes pruned d_ids=-1/d_wts=0.0f
        # or can_inline_route in seams.cpp bypasses inline routing to musa_route_top8.
        seams_slice = "\n".join(self.seams_src.splitlines()[3360:3400])
        hip_slice = "\n".join(self.hip_src.splitlines()[5920:5940])
        has_inline_prune = ("-1" in hip_slice and "0.0f" in hip_slice) or (
            re.search(r"moe_topk|MOE_TOPK|moe_prune|MOE_PROB_THRESH", seams_slice) is not None
        )
        self.assertTrue(
            has_inline_prune,
            "INLINE_TOP8 (imma_u4_experts.hip:5924-5931) and can_inline_route (seams.cpp:3373-3379) "
            "neither prune nor bypass to musa_route_top8 when pruning is active",
        )

    # ------------------------------------------------------------------ R2 --
    def test_r2_existing_downstream_guards_present(self) -> None:
        # Verified guarded sites in imma_u4_experts.hip.
        guarded_sites = [
            ("imma_u4_route_top8_and_compact_dedup_kernel", 5712, "if (eid >= 0)"),
            ("imma_u4_route_top8_and_compact_dedup_r16", 8022, "if (eid >= 0)"),
            ("imma_u4_moe_decode_down_zerosync_combine_kernel", 5312, "id < 0 ? nullptr"),
            ("gu_sk2_dedup_subr2", 7123, "if (eid < 0) return;"),
            ("down_fw256_dedup_subr2", 7551, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_down_fw512_inline_q512_kernel", 19371, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel", 19606, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel", 19855, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel", 20241, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel", 20451, "if (eid < 0) return;"),
            ("imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel", 20828, "if (eid < 0) return;"),
        ]
        lines = self.hip_src.splitlines()
        for label, lineno, needle in guarded_sites:
            window = "\n".join(lines[max(0, lineno - 3) : min(len(lines), lineno + 3)])
            self.assertIn(needle, window, f"Guard disappeared in {label} near L{lineno}")

    def test_r2_u3_gu_sk2_256_guards_negative_eid(self) -> None:
        ln, body = extract_kernel_body(self.hip_src, "imma_u3_moe_decode_gu_sk2_256_kernel")
        # Must guard eid < 0 before indexing d_slots_layer[eid].
        self.assertRegex(
            body,
            r"if\s*\(\s*eid\s*<\s*0\s*\)\s*return\s*;",
            f"Missing `if (eid < 0) return;` guard in imma_u3_moe_decode_gu_sk2_256_kernel "
            f"(def L{ln}, `eid = d_ids[a];` at L19213)",
        )

    # ------------------------------------------------------------------ R3 --
    def test_r3_cpp20_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpp = os.path.join(td, "moe_prune_oracle.cpp")
            exe = os.path.join(td, "moe_prune_oracle")
            with open(cpp, "w", encoding="utf-8") as f:
                f.write(ORACLE_CPP)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"g++ failed:\n{comp.stderr}")
            run = subprocess.run([exe], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"oracle failed:\n{run.stderr}{run.stdout}")
            self.assertIn("ORACLE_OK", run.stdout)

    # ------------------------------------------------------------------ R4 --
    def test_r4_adversarial_mutants_killed(self) -> None:
        ids = [11, 23, 37, 41, 59, 61, 73, 89]
        uniform = [1.0] * 8
        gentle = [3.0, 2.6, 2.2, 1.8, 1.2, 0.6, 0.0, -0.8]

        mutants = [
            ("M1_drop_rank0_guard", uniform, 8, 0.99, {"protect_rank0": False}),
            ("M2_skip_renormalize", uniform, 4, 0.0, {"renormalize": False}),
            ("M3_keep_pruned_eid", uniform, 5, 0.0, {"write_neg_one_id": False}),
            ("M4_keep_pruned_wt", uniform, 5, 0.0, {"write_zero_wt": False}),
            ("M5_off_by_one_max_k", uniform, 6, 0.0, {"use_ge_cutoff": False}),
            ("M6_inverted_thresh", gentle, 8, 0.10, {"invert_thresh": True}),
            ("M7_ignore_prob_thresh", gentle, 8, 0.10, {"apply_thresh": False}),
            ("M8_unclamped_zero_k", uniform, 0, 0.0, {"clamp_min_k1": False, "protect_rank0": False}),
        ]

        # Sanity: baseline reference passes all mutant test inputs.
        for name, vals, k, thresh, _ in mutants:
            b_ids, b_wts = eval_prune_python(vals, ids, k, thresh)
            self.assertIsNone(check_prune_contract(b_ids, b_wts, k, thresh), f"baseline failed on {name}")

        killed = 0
        for name, vals, k, thresh, kwargs in mutants:
            m_ids, m_wts = eval_prune_python(vals, ids, k, thresh, **kwargs)
            err = check_prune_contract(m_ids, m_wts, k, thresh)
            self.assertIsNotNone(err, f"Mutant {name} survived!")
            killed += 1

        self.assertEqual(killed, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
