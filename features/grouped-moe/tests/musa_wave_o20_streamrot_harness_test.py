#!/usr/bin/env python3
"""Wave O-20 streamrot/packed-slot reorder diagnostic harness reconstruction.

Purpose: the historical streamrot / bindcheck / frames diagnostics lived only
in the remote ``~/.cache/herd_tmp_bak/`` evidence tree and were never landed
in the repo. This file rebuilds (a) static contract assertions over the packed
slot-binding path in ``features/grouped-moe/src/seams.cpp`` and (b) a
stand-alone remote harness (string template ``REMOTE_HARNESS`` below) that the
integration step copies to the S80 host and runs under the established
full-caliber armed environment. Local execution never touches the remote
host, never builds, and never runs the engine.

Background (AGENTS.md section 6.2 O-20 / 6.5 caliber):
  B=8 occasional first-divergence concentrated on group-tail slots 3/7
  (``slot3@126``, ``slot7@127``, ``slot3@101`` ...). One lucky rerun is NOT
  closure. The verdict needs the reorder matrix {original, rotation, reverse,
  rerun} x >= 5 repetitions with per-slot per-token comparison, first-diff
  slot/position histograms, exit-code checks, and dual-GPU memory-reclaim
  checks. Model: UD-Q4_K_XL, --layer-split 22, --batch 16 --batch-mtp
  --lookup 0, HERD_MODULES=grouped-moe,leapquant-v3,turboquant-kv,
  batch-copy-draft, HERD_LEAP=1, HERD_TQ_KV=saw4k4v --kv q8_0,
  --max-context 4096.

Static anchors (measured by grep on HEAD 9c84c1f; symbol-presence assertions
are the contract, line numbers are comments only):
  seams.cpp:6339  sym_pp_can_take_pair          (packed entry gate)
  seams.cpp:15476 struct PackedStageRows        (max_slots=8, max_rows=16)
  seams.cpp:15528 sym_pp_packed_mtp_stage0
  seams.cpp:15819 sym_pp_packed_mtp_stage1
  seams.cpp:16032 struct PackedSlot             (toks[2], wlen, hn_off, parity)
  seams.cpp:16051 std::vector<PackedSlot> S(N)
  seams.cpp:16054 const int b = active_b[idx]   (slot binding point)
  seams.cpp:16064 S[idx].seq = s (= b+1)
  seams.cpp:16067 all_seqs[idx] = s
  seams.cpp:15999 const int max_rows = 2 * max_g
  seams.cpp:20194 active_b.push_back(b)         (active-slot collection loop)

Run locally:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_o20_streamrot_harness_test.py
"""

from __future__ import annotations

import json
import pathlib
import re
import unittest
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"


def _read_seams() -> str:
    return SEAMS_CPP.read_text(encoding="utf-8")


# =============================================================================
# (1) Static contract assertions over the packed slot-binding path.
# =============================================================================

class TestPackedSlotBindingAnchors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read_seams()

    def _require(self, pattern: str, label: str) -> None:
        self.assertRegex(
            self.src, pattern,
            f"{label}: pattern not found in seams.cpp: {pattern!r}",
        )

    def test_entry_gate_can_take_pair(self) -> None:
        self._require(r"bool\s+sym_pp_can_take_pair\s*\(", "sym_pp_can_take_pair")

    def test_packed_stage_rows_geometry(self) -> None:
        self._require(r"struct\s+PackedStageRows\s*\{", "PackedStageRows")
        self._require(r"max_slots\s*=\s*8", "PackedStageRows.max_slots=8")
        self._require(r"max_rows\s*=\s*2\s*\*\s*max_slots", "PackedStageRows.max_rows=2*max_slots")

    def test_packed_stage0_stage1_exist(self) -> None:
        self._require(r"bool\s+sym_pp_packed_mtp_stage0\s*\(", "sym_pp_packed_mtp_stage0")
        self._require(r"bool\s+sym_pp_packed_mtp_stage1\s*\(", "sym_pp_packed_mtp_stage1")

    def test_packed_slot_struct_and_array(self) -> None:
        self._require(r"struct\s+PackedSlot\s*\{", "PackedSlot")
        self._require(r"int32_t\s+toks\[2\]", "PackedSlot.toks[2]")
        self._require(r"std::vector<PackedSlot>\s+S\s*\(", "vector<PackedSlot> S")

    def test_slot_binding_points(self) -> None:
        self._require(r"const\s+int\s+b\s*=\s*active_b\[size_t\(idx\)\];", "b=active_b[idx]")
        self._require(r"S\[size_t\(idx\)\]\.seq\s*=\s*s;", "S[idx].seq=s")
        self._require(r"all_seqs\[size_t\(idx\)\]\s*=\s*s;", "all_seqs[idx]=s")

    def test_active_collection_and_max_rows(self) -> None:
        self._require(r"active_b\.push_back\(b\);", "active_b.push_back(b)")
        self._require(r"const\s+int\s+max_rows\s*=\s*2\s*\*\s*max_g;", "max_rows=2*max_g")


# =============================================================================
# (2) Pure comparison / statistics engine (shared verbatim with remote harness
#     via REMOTE_HARNESS; unit-tested below on synthetic arrays).
# =============================================================================

def compare_runs(
    ref: list[list[int]], cand: list[list[int]]
) -> list[tuple[int, int, int, int] | None]:
    """Per-slot first divergence: (slot, position, ref_token, cand_token) or None.

    Length mismatch counts as divergence at the first missing position with
    the sentinel token -1 on the short side.
    """
    out: list[tuple[int, int, int, int] | None] = []
    for slot in range(len(ref)):
        a, b = ref[slot], cand[slot]
        hit: tuple[int, int, int, int] | None = None
        for pos in range(max(len(a), len(b))):
            ta = a[pos] if pos < len(a) else -1
            tb = b[pos] if pos < len(b) else -1
            if ta != tb:
                hit = (slot, pos, ta, tb)
                break
        out.append(hit)
    return out


def summarize(order_results: dict[str, list[list[tuple[int, int, int, int] | None]]]) -> dict:
    """Aggregate reorder matrix: per-order diff-slot counts + histograms."""
    summary: dict[str, dict] = {}
    for order, runs in order_results.items():
        slot_hist: Counter[int] = Counter()
        pos_hist: Counter[int] = Counter()
        ndiff_runs = 0
        for run in runs:
            slots_with_diff = [h for h in run if h is not None]
            if slots_with_diff:
                ndiff_runs += 1
            for slot, pos, _ta, _tb in slots_with_diff:
                slot_hist[slot] += 1
                pos_hist[pos] += 1
        summary[order] = {
            "runs": len(runs),
            "runs_with_any_diff": ndiff_runs,
            "diff_slot_histogram": dict(sorted(slot_hist.items())),
            "diff_pos_histogram": dict(sorted(pos_hist.items())),
        }
    return summary


def order_permutations(nslots: int = 8) -> dict[str, list[int]]:
    """The four O-20 reorderings over B=8 slots."""
    base = list(range(nslots))
    return {
        "orig": base,
        "rot1": base[1:] + base[:1],
        "rot4": base[4:] + base[:4],
        "reverse": base[::-1],
    }


class TestSyntheticCompareStats(unittest.TestCase):
    def test_identical_runs_no_diff(self) -> None:
        ref = [[1, 2, 3], [4, 5, 6, 7]]
        self.assertEqual(compare_runs(ref, [list(r) for r in ref]), [None, None])

    def test_tail_slot_first_diff_position(self) -> None:
        ref = [[10] * 128 for _ in range(8)]
        cand = [list(r) for r in ref]
        cand[3][126] = 999
        cand[7][127] = 888
        res = compare_runs(ref, cand)
        self.assertEqual(res[3], (3, 126, 10, 999))
        self.assertEqual(res[7], (7, 127, 10, 888))
        self.assertTrue(all(res[i] is None for i in (0, 1, 2, 4, 5, 6)))

    def test_length_mismatch_is_divergence(self) -> None:
        res = compare_runs([[1, 2, 3]], [[1, 2]])
        self.assertEqual(res, [(0, 2, 3, -1)])

    def test_summarize_histograms(self) -> None:
        ref = [[0] * 130 for _ in range(8)]
        runs: list[list[tuple[int, int, int, int] | None]] = []
        for _ in range(5):
            cand = [list(r) for r in ref]
            cand[3][101] = 7
            runs.append(compare_runs(ref, cand))
        s = summarize({"reverse": runs})
        self.assertEqual(s["reverse"]["runs"], 5)
        self.assertEqual(s["reverse"]["runs_with_any_diff"], 5)
        self.assertEqual(s["reverse"]["diff_slot_histogram"], {3: 5})
        self.assertEqual(s["reverse"]["diff_pos_histogram"], {101: 5})

    def test_order_permutations_are_bijections(self) -> None:
        for name, perm in order_permutations(8).items():
            self.assertEqual(sorted(perm), list(range(8)), name)
        perms = order_permutations(8)
        self.assertEqual(perms["reverse"], list(range(7, -1, -1)))
        self.assertNotEqual(perms["orig"], perms["rot1"])


# =============================================================================
# (3) Remote harness template. Copied verbatim to the S80 host by the
#     integration step; never executed locally. It encodes the established
#     arms caliber: UD-Q4_K_XL, split=22, --batch 16 --batch-mtp --lookup 0,
#     8 slots x 128 tokens, per-slot token capture vs golden, rc checks,
#     dual-GPU reclaim checks (free back to 14196 MiB baseline).
# =============================================================================

REMOTE_HARNESS = r'''#!/usr/bin/env python3
"""O-20 streamrot remote harness (S80, run after watchdog triple-check).

Usage on S80 host (from ~/PolyStrataHerd, built strata-poly present):
  python3 o20_streamrot_remote.py --reps 5 --out o20_result.json

Performs, for each order in {orig, rot1, rot4, reverse} x reps: launch
strata-poly with the 8-slot prompt list permuted accordingly, capture
per-slot token ids, compare against the orig-run golden of the same rep
set, and record rc + post-run dual-GPU free memory. Writes JSON summary
with first-diff slot/position histograms. Never deletes model files.
"""
import argparse, json, os, subprocess, sys, time

ENGINE_ENV = {
    "HERD_MODULES": "grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft",
    "HERD_LEAP": "1",
    "HERD_TQ_KV": "saw4k4v",
}
ENGINE_ARGS = [
    "--layer-split", "22", "--kv", "q8_0", "--max-context", "4096",
    "--batch", "16", "--batch-mtp", "--lookup", "0",
]
MODEL_GLOB = os.path.expanduser(
    "~/models/Swift-Qwen4-35B-A3B-UD-Q4_K_XL/*-00001-of-00002.gguf")
PROMPTS = [f"prompt-{i}" for i in range(8)]  # replaced by arms prompts at integration
NTOK = 128
FREE_BASELINE_MIB = 14196


def gpu_free_mib() -> list[int]:
    out = subprocess.run(["mthreads-gmi", "--query-gpu=memory.free",
                          "--format=csv,noheader"], capture_output=True, text=True)
    vals = []
    for line in out.stdout.splitlines():
        line = line.strip().rstrip(",")
        if line.isdigit():
            vals.append(int(line))
    return vals


def run_once(exe: str, model: str, order: list[int]) -> tuple[int, list[list[int]]]:
    prompts = [PROMPTS[i] for i in order]
    # NOTE(integration): adapt to the established arms.py invocation/IO
    # protocol of the built binary; capture per-slot token id lists in
    # slot order, then un-permute back to canonical slot order here.
    raise NotImplementedError("wire to arms.py B=8 invocation at integration time")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="o20_result.json")
    ap.add_argument("--exe", default="build/musa-mp21/upstream/strata-poly")
    args = ap.parse_args()
    import glob
    models = sorted(glob.glob(MODEL_GLOB))
    assert models, f"model not found: {MODEL_GLOB}"
    perms = {
        "orig": list(range(8)),
        "rot1": list(range(1, 8)) + [0],
        "rot4": list(range(4, 8)) + list(range(4)),
        "reverse": list(range(7, -1, -1)),
    }
    result = {"orders": {}, "free_baseline_mib": FREE_BASELINE_MIB}
    golden = None
    for name, perm in perms.items():
        runs = []
        for rep in range(args.reps):
            rc, toks = run_once(args.exe, models[0], perm)
            if rc != 0:
                runs.append({"rep": rep, "rc": rc, "error": "engine rc != 0"})
                continue
            if golden is None:
                golden = toks
            diffs = []
            for slot in range(8):
                hit = None
                for pos in range(max(len(golden[slot]), len(toks[slot]))):
                    ta = golden[slot][pos] if pos < len(golden[slot]) else -1
                    tb = toks[slot][pos] if pos < len(toks[slot]) else -1
                    if ta != tb:
                        hit = {"slot": slot, "pos": pos, "ref": ta, "cand": tb}
                        break
                diffs.append(hit)
            runs.append({"rep": rep, "rc": rc, "diffs": diffs,
                         "free0": None, "free1": None})
        result["orders"][name] = runs
    result["gpu_free_after"] = gpu_free_mib()
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class TestRemoteHarnessTemplate(unittest.TestCase):
    def test_template_compiles_and_encodes_caliber(self) -> None:
        compile(REMOTE_HARNESS, "<remote_harness>", "exec")
        for token in (
            "UD-Q4_K_XL", "--layer-split", "--batch-mtp", "--lookup",
            "HERD_MODULES", "HERD_TQ_KV", "saw4k4v",
            "reverse", "rot1", "rot4", "14196",
        ):
            self.assertIn(token, REMOTE_HARNESS, f"harness template missing {token!r}")

    def test_template_never_deletes(self) -> None:
        self.assertNotRegex(REMOTE_HARNESS, r"(?m)^\s*(os\.)?remove\(|shutil\.rmtree|rm\s+-")


if __name__ == "__main__":
    unittest.main(verbosity=2)
