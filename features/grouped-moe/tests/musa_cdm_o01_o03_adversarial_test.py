#!/usr/bin/env python3
"""Adversarial QA for the CDM probe (tools/musa_cdm_o01_o03_probe.cpp), O-01/O-03.

History this file exists to prevent repeating (AGENTS.md SS6.1 item 7, O-03):
  * an old stitch probe indexed outputs as s*64+b, needed 1024 rows for 16 steps
    but allocated 256 -> timeout=10005 was probably flag overwrite; whole group void;
  * an old 4-way fork-join had partially overlapping output regions;
  * checking only the first element / an all-constant XOR / not rechecking the
    exit code after a timing segment is NOT correctness evidence.

Ordered requirements (precedence preserved, CCT subsets):
  R1 region disjointness & allocation >= steps x per-step words (incl. the
     2-way sibling writes in graph_cache / warm_cache cross-node arm, and the
     64-node chain);
  R2 validation strength: every timed replay's output is fully checked against
     an independently computed expectation, per element -- not an aggregate
     that permutations/compensating edits can fool;
  R3 add/check pairing: every graph launch's rc is checked, timing segments
     re-verify the child rc (WIFEXITED/WEXITSTATUS), O01 field readbacks are
     exact comparisons;
  R4 a real join consumption (a node depending on BOTH sibling producers) and
     conditional closure arms (reject/EOS/cancel/KV-after-IF/cross-card
     handshake) either exist or are pinned as open gaps -- never silently green.

Local runs: pure source-static + host-simulation checks only. Anything needing
the mp_21 device is a skipped table row with the exact remote command.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_cdm_o01_o03_adversarial_test.py
Remote (integration point owns machine time, NOT this QA wave):
  mcc -O3 -std=c++17 --offload-arch=mp_21 -D__MUSA_BUILD__ -x musa \
      tools/musa_cdm_o01_o03_probe.cpp -o /tmp/herd-cdm-probe -lmusart -ldl -pthread
  /tmp/herd-cdm-probe --all
"""

from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
PROBE = ROOT / "tools/musa_cdm_o01_o03_probe.cpp"
UINT32_MAX = 0xFFFFFFFF


def probe_src() -> str:
    return PROBE.read_text(encoding="utf-8")


def line_no(src: str, needle: str) -> int:
    idx = src.find(needle)
    assert idx >= 0, f"anchor not found in probe source: {needle!r}"
    return src.count("\n", 0, idx) + 1


def const_int(src: str, name: str) -> int:
    m = re.search(rf"{name}\s*=\s*([0-9']+)", src)
    assert m, f"constant {name} not found"
    return int(m.group(1).replace("'", ""))


def intervals_overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# ---------------------------------------------------------------------------
# CCT coordinate table for the conditional-closure gap (R4).
# Axes: trigger {reject_step_k, eos_at_0, cancel_mid_IF, accept_all}
#       x arm-continuation {WHILE continues, stops, body-never-entered}
#       x state-after {KV-equal-to-serial-reference, KV-divergent}
# Feasible rows are the physically meaningful ones; each row is ONE remote
# witness even where the requirement subset {R4} repeats, because the
# observable signature (executed count, final KV equality) differs per row.
# ---------------------------------------------------------------------------
CLOSURE_ROWS = [
    # (case, trigger, expected_executed_body_count, expected_kv)
    ("reject_at_3", {"reject_step": 3}, 3, "equals_serial_prefix"),
    ("eos_at_0", {"eos_step": 0}, 0, "equals_serial_prefix"),
    ("cancel_in_if_arm", {"cancel": "during_if_true"}, 0, "equals_serial_prefix_then_no_body"),
    ("accept_all_64", {"reject_step": None}, 64, "equals_serial_full"),
    ("reject_at_63", {"reject_step": 63}, 63, "equals_serial_prefix"),
]
REMOTE_BUILD = (
    "mcc -O3 -std=c++17 --offload-arch=mp_21 -D__MUSA_BUILD__ -x musa "
    "tools/musa_cdm_o01_o03_probe.cpp -o /tmp/herd-cdm-probe -lmusart -ldl -pthread"
)


class ProbeGeometryTest(unittest.TestCase):
    """R1: output regions pairwise disjoint, allocation covers every write."""

    @classmethod
    def setUpClass(cls):
        cls.src = probe_src()
        cls.k_blocks = const_int(cls.src, "kBlocks")
        cls.k_threads = const_int(cls.src, "kThreads")
        cls.k_chain = const_int(cls.src, "kChainNodes")

    def test_graph_constants_sane(self):
        self.assertEqual((self.k_blocks, self.k_threads, self.k_chain), (32, 256, 64))
        # Scratch is sized in *words*; the two graph_cache arms that write a
        # second region must allocate 2*words (anchor: both Scratch sites).
        sites = re.findall(r"Scratch probe\(([^)]*)\)", self.src)
        self.assertEqual(len(sites), 2, f"expected 2 Scratch sites, got {sites}")
        for site in sites:
            self.assertEqual(site.strip(), "2 * words", site)

    def test_read_kernel_write_range(self):
        # Anchor: read_matrix/read_with_warm_warps index out[bx*blockDim.x+tid],
        # bx in [0,kBlocks), tid in [0,block). Whole grid => [0, kBlocks*block).
        self.assertIn("out[blockIdx.x * blockDim.x + threadIdx.x]", self.src)
        words = self.k_blocks * self.k_threads
        self.assertTrue(0 <= words <= 2 * words)

    def test_sibling_regions_disjoint_graph_cache(self):
        # Anchors: second read goes to probe.output + words; measure covers 2*words.
        self.assertIn("probe.output + words", self.src)
        self.assertIn("graph.add(read_matrix<false>, kBlocks, kThreads, edge ? a : nullptr, src, probe.output + words)",
                      self.src)
        words = self.k_blocks * self.k_threads
        region_a = (0, words)
        region_b = (words, 2 * words)
        self.assertFalse(intervals_overlap(region_a, region_b),
                         f"sibling regions overlap: {region_a} vs {region_b}")
        alloc = 2 * words
        self.assertLessEqual(region_b[1], alloc, "second sibling writes past allocation")

    def test_sibling_regions_disjoint_warm_cross_node(self):
        # warm_cache: warmer=2*warp, threads=4*warp; cross-node second read at +words.
        self.assertIn("probe.output + words, warmer", self.src)
        self.assertIn('split.add(read_with_warm_warps<false>, kBlocks, threads, warm, src, probe.output + words, warmer)',
                      self.src)
        for warp in (16, 32, 64):
            threads = 4 * warp
            words = self.k_blocks * threads
            region_a, region_b = (0, words), (words, 2 * words)
            self.assertFalse(intervals_overlap(region_a, region_b), f"warp={warp}")
        # Source-side guard: probe refuses to run unless 4 warps fit a block.
        self.assertIn("properties.warpSize > properties.maxThreadsPerBlock / 4", self.src)

    def test_chain_steps_fit_allocation(self):
        # The historical failure: steps*writelong > rows allocated. Pin both sides.
        self.assertIn("probe.output + i", self.src)  # memory_chain: 1 word per node
        self.assertIn("traffic ? kChainNodes : 0", self.src)  # checksum = #memory nodes
        alloc_words = 2 * self.k_blocks * self.k_threads
        needed = self.k_chain * 1
        self.assertGreaterEqual(alloc_words, needed,
                                f"chain needs {needed} words, Scratch has {alloc_words} "
                                f"(anchor line {line_no(self.src, 'probe.output + i')})")

    def test_empty_chain_writes_nothing(self):
        # words==0 measure arm is only legitimate because the nodes are empty_node.
        self.assertIn("graph.add(empty_node, 1, 32, previous)", self.src)
        self.assertTrue(re.search(r"traffic \? kChainNodes : 0, traffic \? kChainNodes : 0, 0, kChainNodes",
                                  self.src))

    def test_no_historical_s64b_indexing(self):
        # Direct regression for the voided stitch probe: no `s*64+...` style
        # flat index computed from step*64 anywhere in the current probe.
        self.assertIsNone(re.search(r"\*\s*64\s*\+", self.src),
                          "probe contains a step*64+ flat index (historical overwrite pattern)")
        # residence writes exactly out[blockIdx.x] over kBlocks intervals.
        self.assertIn("out[blockIdx.x] = {begin, end}", self.src)
        self.assertIn("std::array<Interval, kBlocks> samples", self.src)


class ValidationStrengthTest(unittest.TestCase):
    """R2/R3: full-element validation on every timed replay; rc rechecked."""

    @classmethod
    def setUpClass(cls):
        cls.src = probe_src()

    def test_measure_validates_every_timed_replay(self):
        # Anchors inside Scratch::measure's elapsed loop.
        loop = self.src[self.src.find("for (float& ms : elapsed)"):]
        loop = loop[: loop.find("std::sort(elapsed.begin()")]
        self.assertIn("musaMemcpy(checkwords.data(), output, out_bytes, musaMemcpyDeviceToHost)", loop,
                      f"timed replay output not copied back for validation (line {line_no(self.src, 'for (float& ms : elapsed)')})")
        self.assertIn("checkwords[i] == kIncomplete", loop, "per-element incomplete sentinel not checked")
        self.assertIn("actual != checksum", loop, "aggregate checksum not compared per replay")
        self.assertIn("stop(name, \"checksum mismatch\")", loop)
        # The copy+validate must happen on EVERY timed iteration, i.e. inside
        # the elapsed loop, not once after it (historical timing-segment trap).
        self.assertLess(loop.find("copy checksum"), loop.find("invalid elapsed time") if "invalid elapsed time" in loop else len(loop))

    def test_warmup_launch_is_the_only_unvalidated_launch(self):
        # measure() launches once before timing ("Warm graph metadata"). That
        # launch is inside the same stream before a 0xff memset, so a garbage
        # warmup cannot leak into a timed replay -- but pin that the memset
        # really precedes each timed launch, otherwise this test goes RED.
        warm = self.src.find("Warm graph metadata before timing")
        timed_memset = self.src.find("clear checksum", warm)
        self.assertGreater(warm, 0)
        self.assertGreater(timed_memset, warm)
        self.assertIn("0xff", self.src[timed_memset - 200: timed_memset + 200])

    def test_input_pattern_is_nonconstant(self):
        # Host input: v = 1 + i%251, uint4(v, v+1, v+2, v+3). Simulate and prove
        # per-vector contents vary (an all-constant XOR probe would pass here
        # only if the pattern degenerated).
        self.assertIn("1u + i % 251u", self.src)
        self.assertIn("make_uint4(v, v + 1, v + 2, v + 3)", self.src)
        vectors = []
        for i in range(512):
            v = 1 + i % 251
            vectors.append((v, v + 1, v + 2, v + 3))
        self.assertGreater(len(set(vectors)), 100, "input degenerated to near-constant")
        sums = {sum(v) for v in vectors}
        self.assertGreater(len(sums), 100, "per-vector sums must vary across the matrix")

    def test_o01_field_readbacks_are_exact(self):
        # Each O01 node probe compares full fields, not just one word.
        for fn, needle in [
            ("probe_atomic", "result.accumulator != initial.accumulator + initial.operand"),
            ("probe_wait_write", "result.signal != written || result.after_wait != marker"),
            ("probe_conditional", "result.branch != (launch_value == 0 ? initial.branch : marker)"),
        ]:
            start = self.src.find(f"void {fn}(")
            self.assertGreater(start, 0, f"{fn} missing")
            body = self.src[start:start + 4000]
            self.assertIn(needle, body, f"{fn} readback weakened (line {line_no(self.src, needle)})")

    def test_child_exit_status_rechecked(self):
        # residence_pair: spawn -> waitpid loop -> WIFEXITED && WEXITSTATUS==0.
        self.assertIn("WIFEXITED(status) || WEXITSTATUS(status) != 0", self.src)
        self.assertIn("o14 child failed", self.src)
        # EINTR retry loop present (a bare waitpid would falsely fail on signal).
        self.assertIn("errno == EINTR", self.src)
        # Driver path: dlclose is reached only after rc propagate (no silent 0).
        self.assertIn("if (rc != 0) return rc;", self.src)

    def test_sum_only_validation_permits_permutation(self):
        """Green contract (probe upgraded): Scratch::measure now compares
        every element against host-formula expectations (expected_words /
        expected_join) on every replay, so a permutation, a region swap, or
        a zero+double compensating edit -- all sum-preserving -- is rejected
        at the first mismatching element. Anchors pinned to the live probe."""
        src = self.src
        # Per-element comparison loops with named stop() rejection.
        self.assertIn("checkwords[i] != (*expected_words)[i]", src,
                      f"expected_words loop gone (anchor line "
                      f"{line_no(src, 'expected_words')})")
        self.assertIn('stop(name, "per-element mismatch region 0")', src)
        self.assertIn("join_check[i] != (*expected_join)[i]", src)
        self.assertIn('stop(name, "per-element mismatch join region")', src)
        # Optional-parameter shape: both expectation pointers exist and are
        # size-guarded before comparison.
        self.assertRegex(src, r"const std::vector<std::uint32_t>\* expected_words")
        self.assertRegex(src, r"const std::vector<std::uint32_t>\* expected_join")
        self.assertIn("expected_words->size() != words", src)
        self.assertIn("join_check.size() != expected_join->size()", src)
        # Every measure() call site passes a non-null expectation pointer.
        # empty_chain passes nullptr only when traffic is false (words==0,
        # nothing to check); the traffic branch passes &chain_want.
        calls = re.findall(r"\.measure\((.*?)\)\s*;", src, re.S)
        self.assertEqual(len(calls), 5, f"measure call sites changed: {len(calls)}")
        joined = " ".join(calls)
        for needle in ("&want", "&both_regions, &join_want",
                       "traffic ? &chain_want : nullptr"):
            self.assertIn(needle, joined,
                          f"a measure call site lost its expectation pointer: {needle}")


class JoinAndClosureGapTest(unittest.TestCase):
    """R4: join consumption + conditional closure. Gaps must be loud, not green."""

    @classmethod
    def setUpClass(cls):
        cls.src = probe_src()

    def test_graph_helper_accepts_multi_dependency_join(self):
        """Green contract (probe upgraded): Graph's core add takes a
        dependency array + count (max 4 parents, abort beyond), and both the
        sibling_reads/A_to_B arm and the cross_node arm launch a real
        join_sum node ordered after BOTH producers into an independently
        allocated join region. The legacy single-dependency overload remains
        as a thin forwarder (existing call sites unchanged)."""
        src = self.src
        # Core multi-dependency signature + hard parent cap.
        self.assertRegex(src, r"musaGraphNode_t\* dependencies,\s*unsigned dependency_count")
        self.assertIn("if (dependency_count > 4) stop(", src)
        self.assertIn("dependency_count ? dependencies : nullptr", src)
        # Join kernel exists and adds element-wise.
        self.assertIn("__global__ void join_sum(", src)
        self.assertIn("out[i] = a[i] + b[i];", src)
        # Both arms wire a real two-parent join into the exclusive region.
        self.assertEqual(src.count("musaGraphNode_t parents[2]{"), 2,
                         "want exactly two join parent arrays (sibling + cross_node)")
        self.assertEqual(src.count("probe.join_output"), 2,
                         "both join nodes must target probe.join_output")
        self.assertIn("graph.add(join_sum,", src)
        self.assertIn("split.add(join_sum,", src)
        # Join region is independently allocated, never an output sub-slice.
        self.assertIn("void allocate_join(unsigned words)", src)
        self.assertIn("probe.allocate_join(words);", src)

    def test_probe_has_no_closure_arms_RED_marker(self):
        # Pin the absence so adding an arm forces a conscious update here.
        # (Any of these tokens appearing means the closure table below gained
        # a runnable witness and skipped rows must be converted, not kept.)
        lowered = self.src.lower()
        for token in ("reject", "cancel"):
            self.assertNotIn(token, lowered, f"probe grew a '{token}' arm; un-skip CLOSURE_ROWS witnesses")
        self.assertNotIn("EOS", self.src, "probe grew an EOS arm; un-skip CLOSURE_ROWS witnesses")

    def test_closure_table_shape(self):
        # Table integrity (locally checkable half of R4): counts are prefixes,
        # the five rows are pairwise distinguishable by (count, kv) signature.
        signatures = {(row[2], row[3]) for row in CLOSURE_ROWS}
        self.assertEqual(len(signatures), len(CLOSURE_ROWS),
                         "closure rows collide on observable signature")
        for name, trig, count, kv in CLOSURE_ROWS:
            step = trig.get("reject_step", trig.get("eos_step"))
            if step is not None:
                self.assertEqual(count, step, f"{name}: executed count must equal stop step")
        self.assertEqual({r[0] for r in CLOSURE_ROWS},
                         {"reject_at_3", "eos_at_0", "cancel_in_if_arm", "accept_all_64", "reject_at_63"})

    @unittest.skip("remote-only: conditional closure arms do not exist in the probe yet; "
                   "integration point must build+run before converting rows to real tests. "
                   f"cmd: {REMOTE_BUILD} && /tmp/herd-cdm-probe --test=o01")
    def test_closure_rows_remote(self):
        # Never executed locally. Each CLOSURE_ROWS row maps to a required
        # observable: WHILE executed count == stop step, final KV == serial
        # reference prefix, rc==0, no device hang (probe self-deadline 20s).
        for name, _trig, count, kv in CLOSURE_ROWS:  # pragma: no cover - remote only
            self.assertGreaterEqual(count, 0, name)
            self.assertTrue(kv.startswith("equals_serial"), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
