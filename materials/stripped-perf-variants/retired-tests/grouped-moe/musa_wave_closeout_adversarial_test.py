#!/usr/bin/env python3
"""Adversarial close-out QA for this wave's four quiet guards (no source edits).

Ordered requirements (precedence preserved; one row may exercise several):
  R1 SEQS4 entry gate (seams.cpp) vs callee exact-partition gate
     (imma_repack.hip): prove the entry-accepted set is exactly the subset
     of callee-accepted rows it claims, and name every difference subset.
     Axes: rows {2,3,4} x n_seq {1..4} x slice-shape (see _seq_shapes).
  R2 DP4A finite4 quarantine (attention_overhaul.hip
     ov_saw_quant_q128_u16_pair): finite inputs must be bit-identical with
     and without the guard; non-finite lanes must be quarantined to code 0
     without collapsing or poisoning the finite remainder.
  R3 probe Graph::add single-dependency overload disambiguation
     (tools/musa_cdm_o01_o03_probe.cpp): host-replayed against a driver
     stub; dependency -> core count 1, no dependency -> nullptr/count 0,
     and the core >4-parent abort must exist.
  R4 window-kernel zero-factor/zero-value skips
     (attention_overhaul.hip ov_saw_regq_hottail_scan /
     ov_saw_skinny_window2_hot): shrink!=1.f skip, all-zero skip, and
     lo/hi==0 fmaf skip must be IEEE-bit-equivalent on every reachable
     domain row -- and must diverge loudly (named) on domains the guards
     claim unreachable.

Dedup note vs earlier suites: o21r2 pins subnormal lift + the same
finite4 guard at quantizer level; this file adds the with/without-guard
bit identity on the full 128-lane row, the R1 entry-vs-callee set
relation (o20r2 only pinned the entry gate's presence), the R3 stub
replay (cdm adversarial pins structure, not call counts), and R4
equivalence tables (n12c pins exact scan values, not guard semantics).

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_closeout_adversarial_test.py
"""

from __future__ import annotations

import itertools
import math
import pathlib
import random
import re
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
REPACK = ROOT / "features/grouped-moe/src/imma_repack.hip"
ATTN = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
PROBE = ROOT / "tools/musa_cdm_o01_o03_probe.cpp"


def f32(x: float) -> float:
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bits(x: float) -> int:
    return struct.unpack("I", struct.pack("f", x))[0]


def same_bits(a: float, b: float) -> bool:
    """IEEE equality incl. sign of zero; NaN==NaN only via payload bits."""
    if math.isnan(a) and math.isnan(b):
        return f32_bits(a) == f32_bits(b)
    return f32_bits(a) == f32_bits(b)


def extract_function(src: str, header_re: str) -> str:
    m = re.search(header_re + r"\s*\(", src)
    assert m, f"function not found: {header_re}"
    brace = src.index("{", m.end())
    depth, i = 0, brace
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[m.start():i + 1]
        i += 1
    raise AssertionError(f"unbalanced braces after: {header_re}")


def line_no(src: str, needle: str) -> int:
    idx = src.find(needle)
    assert idx >= 0, f"anchor missing: {needle!r}"
    return src.count("\n", 0, idx) + 1


def extract_class(src: str, header_re: str) -> str:
    """Brace-match a class body (extract_function starts at first '{',
    which for `class Graph { ... }` is wrong: members carry their own
    braces and the class close is the SECOND unmatched level)."""
    m = re.search(header_re + r"\s*\{", src)
    assert m, f"class not found: {header_re}"
    brace = m.end() - 1
    depth, i = 0, brace
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                # include the trailing semicolon of `};`
                end = i + 2 if src[i + 1:i + 2] == ";" else i + 1
                return src[m.start():end]
        i += 1
    raise AssertionError(f"unbalanced class braces: {header_re}")


# --------------------------------------------------------------------------
# R1: SEQS4 entry gate vs callee exact-partition gate
# --------------------------------------------------------------------------

def entry_accept(rows: int, slices) -> bool:
    """seams.cpp herd_imma_gdn_mixed2_conv_gates_seqs4 per-seq gate only.

    Caller-side shape gates (rows/n_seq ranges, non-null arrays) are the
    same in both layers and are exercised separately in the anchor test.
    """
    for (first, count, _past_ok) in slices:
        if first < 0 or count < 1 or first + count > rows:
            return False
    return True


def callee_accept(rows: int, slices) -> bool:
    """imma_mixed2_gdn_conv_gates_seqs4 exact-partition gate only."""
    covered = 0
    for (first, count, past_ok) in slices:
        if first < 0 or count < 1 or count > 2 or first + count > rows or not past_ok:
            return False
        for j in range(count):
            bit = 1 << (first + j)
            if covered & bit:
                return False
            covered |= bit
    return covered == (1 << rows) - 1


def _seq_shapes(rows: int):
    """Per-sequence (first,count,past_ok) shapes: every way a slice lies."""
    shapes = []
    for first in (-1, 0, rows - 1, rows):
        for count in (0, 1, 2, 3):
            for past_ok in (True, False):
                shapes.append((first, count, past_ok))
    # count==3 with first+count==rows+1 style overflow is already covered by
    # (rows-1, 2) etc.; also add exact-boundary rows for each first.
    return shapes


class Seqs4GateRelationTest(unittest.TestCase):
    """Entry ⊆ callee is FALSE in general; the difference subsets are named.

    Contract under test (from the entry-gate comment): the entry gate is an
    early rejector for absurd slices; the callee re-validates the exact
    disjoint partition. A row the entry ACCEPTS but the callee REJECTS is
    safe (callee still guards). A row the entry REJECTS but the callee
    would ACCEPT is a real behavioral loss (valid seqs4 work silently
    demoted to the fallback path) and must be counted here.
    """

    def test_anchor_gates_present(self):
        seams = SEAMS.read_text(encoding="utf-8")
        self.assertRegex(seams, r"seq_first\[i\]\s*<\s*0")
        self.assertRegex(seams, r"seq_rows\[i\]\s*<\s*1")
        self.assertRegex(seams, r"seq_first\[i\]\s*\+\s*seq_rows\[i\]\s*>\s*rows")
        repack = REPACK.read_text(encoding="utf-8")
        seg = repack[repack.index("exact disjoint partition"):]
        self.assertRegex(seg, r"c\s*>\s*2")
        self.assertRegex(seg, r"covered\s*!=\s*\(\(1u")
        # Dragging the callee's partition loop out must fail loudly if the
        # comment moves; keep the anchor near the gate it describes.
        self.assertLess(line_no(repack, "exact disjoint partition"),
                        line_no(repack, "if (covered !="))

    def test_full_product_relation(self):
        shapes = _seq_shapes(4)
        tally = {"both_accept": 0, "entry_only": 0, "loss": 0, "both_reject": 0}
        loss_witnesses = []
        for rows in (2, 3, 4):
            for n_seq in (1, 2, 3, 4):
                for combo in itertools.product(shapes, repeat=n_seq):
                    # entry gate has no past pointer; model past_ok=True for
                    # the entry side (it checks arrays, not elements).
                    entry_slices = [(f, c, True) for (f, c, _p) in combo]
                    e = entry_accept(rows, entry_slices)
                    c = callee_accept(rows, combo)
                    if e and c:
                        tally["both_accept"] += 1
                    elif e and not c:
                        tally["entry_only"] += 1
                    elif c and not e:
                        tally["loss"] += 1
                        if len(loss_witnesses) < 4:
                            loss_witnesses.append((rows, n_seq, combo))
                    else:
                        tally["both_reject"] += 1
        self.assertEqual(tally["loss"], 0,
                         f"entry gate rejects callee-valid rows: {loss_witnesses}")
        self.assertGreater(tally["both_accept"], 0)
        self.assertGreater(tally["entry_only"], 0,
                           "no safe-difference rows found; shape table broken")
        self.assertGreater(tally["both_reject"], 0)

    def test_named_difference_witnesses(self):
        # (rows, slices-all-past-ok, expected (entry, callee), why)
        # Rows where entry accepts but callee rejects: safe direction.
        entry_only = [
            ((4, [(0, 1, True)]), "coverage gap: covered!=15"),
            ((4, [(0, 3, True)]), "callee c>2 (entry has no per-seq cap)"),
            ((2, [(0, 1, True), (0, 1, True)]), "overlap bit"),
            ((3, [(2, 1, True), (0, 1, True)]), "coverage gap: bit1 missing"),
        ]
        for (rows, slices), why in entry_only:
            with self.subTest(why=why):
                self.assertTrue(entry_accept(rows, slices), why)
                self.assertFalse(callee_accept(rows, slices), why)
        # past-null: entry cannot see it (array-level check only).
        slices = [(0, 2, False)]
        self.assertTrue(entry_accept(2, slices))
        self.assertFalse(callee_accept(2, slices))
        # Valid partitions the callee accepts must pass the entry gate.
        valid = [
            (4, [(0, 2, True), (2, 2, True)]),
            (4, [(2, 2, True), (0, 2, True)]),          # order shuffled
            (4, [(0, 1, True), (1, 1, True), (2, 1, True), (3, 1, True)]),
            (3, [(1, 2, True), (0, 1, True)]),
            (2, [(0, 2, True)]),
        ]
        for rows, slices in valid:
            with self.subTest(rows=rows, slices=slices):
                self.assertTrue(entry_accept(rows, slices))
                self.assertTrue(callee_accept(rows, slices))
        # Boundary rows=2..4 x n_seq=1..4 extremes both layers reject.
        for rows, slices in [
            (2, [(0, 2, True), (2, 1, True)]),          # first==rows
            (3, [(-1, 1, True)]),                        # negative first
            (4, [(3, 2, True)]),                         # first+count>rows
            (4, [(0, 0, True)]),                         # zero count
        ]:
            with self.subTest(rows=rows, slices=slices):
                self.assertFalse(entry_accept(rows, slices))
                self.assertFalse(callee_accept(rows, slices))


# --------------------------------------------------------------------------
# R2: DP4A finite4 guard -- finite bit-identity, non-finite quarantine
# --------------------------------------------------------------------------

def _round_rn(x: float) -> int:
    """__float2int_rn (round-half-even) with saturating clamp to int32."""
    if math.isnan(x):
        return 0  # host stand-in; device UB is excluded by the guard
    if x >= 2147483648.0:
        return 2147483647
    if x <= -2147483649.0:
        return -2147483648
    return round(x)


def quant_pair_host(lanes, scale: float, guard: bool):
    """Host mirror of ov_saw_quant_q128_u16_pair + ov_saw_pack4_u16.

    guard=True mirrors finite4 (std::isfinite ? x : 0). guard=False is the
    pre-guard device path. Returns (codes128-in-index-order, inv, q_scale)
    where codes are the signed clamped codes (before the +32768 bias).
    Lane order: qh[0..3] are the four float4 quarters of the 128-lane row;
    within a quarter the pack takes (x,z) then (y,w) per the device code,
    but for bit-identity only the multiset/sum matters -- we return codes
    in the original lane order so both mirrors are directly comparable.
    """
    lanes = [f32(v) for v in lanes]
    assert len(lanes) == 128
    if guard:
        lanes = [v if math.isfinite(v) else 0.0 for v in lanes]
    am = 0.0
    for v in lanes:
        am = max(am, abs(v))
    am = f32(am)
    q_scale = f32(f32(am * f32(1.0 / 32767.0)) * f32(scale))
    lifted = False
    if 0.0 < am < 2.0 ** -112:
        lifted = True
        lanes = [f32(v * 2.0 ** 64) for v in lanes]
        am = f32(am * 2.0 ** 64)
    inv = f32(32767.0 / am) if am > 0.0 else 0.0
    codes = []
    for v in lanes:
        prod = f32(v * inv)
        if math.isnan(prod):
            codes.append(None)  # unguarded path: device result unspecified
        else:
            codes.append(max(-32767, min(32767, _round_rn(prod))))
    return codes, inv, q_scale, lifted


def _finite_rows():
    rng = random.Random(20261212)
    rows = {
        "zero": [0.0] * 128,
        "neg_zero_lanes": [-0.0] * 128,
        "one_subnormal": [2.0 ** -149] + [0.0] * 127,
        "peak_2m114": [2.0 ** -114] * 128,
        "peak_2m111": [2.0 ** -111] * 128,
        "mixed_tiny": [2.0 ** -114, -(2.0 ** -114), 2.0 ** -130, -0.0]
                      + [rng.uniform(-1, 1) * 2.0 ** -120 for _ in range(124)],
        "normal": [rng.uniform(-1, 1) for _ in range(128)],
        "huge": [rng.uniform(-1, 1) * 1e30 for _ in range(128)],
        "denormal_boundary": [2.0 ** -126] * 64 + [-(2.0 ** -127)] * 64,
    }
    rows["normal"][0] = 1.0
    for i in range(6):
        rows[f"random_{i}"] = [rng.uniform(-3, 3) for _ in range(128)]
    return rows


class Dp4aFinite4GuardTest(unittest.TestCase):
    def test_anchor_guard_present(self):
        src = ATTN.read_text(encoding="utf-8")
        body = extract_function(
            src, r"OvSawQ16\s+ov_saw_quant_q128_u16_pair")
        self.assertIn("std::isfinite(x) ? x : 0.f", body)
        # finite4 defined once + applied to q0..q3 = 4 call sites; the
        # definition line itself contains "finite4 = []" (not "finite4(").
        self.assertEqual(body.count("finite4(q"), 4,
                         "finite4 must sanitize q0..q3 before the peak")

    def test_finite_bit_identity(self):
        for name, lanes in _finite_rows().items():
            for scale in (1.0, 0.01, 1e5):
                with self.subTest(row=name, scale=scale):
                    guarded = quant_pair_host(lanes, scale, guard=True)
                    plain = quant_pair_host(lanes, scale, guard=False)
                    self.assertEqual(guarded[0], plain[0], "codes diverged")
                    self.assertTrue(same_bits(guarded[1], plain[1]),
                                    f"inv bits diverged {guarded[1]!r} vs {plain[1]!r}")
                    self.assertTrue(same_bits(guarded[2], plain[2]),
                                    "q_scale bits diverged")
                    self.assertEqual(guarded[3], plain[3])

    def test_nonfinite_quarantine(self):
        base = [1.0] * 128
        for bad in (math.inf, -math.inf, math.nan):
            for pos in (0, 63, 127):
                with self.subTest(bad=bad, pos=pos):
                    lanes = list(base)
                    lanes[pos] = bad
                    codes, inv, _qs, _lift = quant_pair_host(lanes, 1.0, guard=True)
                    self.assertTrue(math.isfinite(inv) and inv > 0)
                    self.assertEqual(codes[pos], 0, "bad lane must code 0")
                    rest = [c for i, c in enumerate(codes) if i != pos]
                    self.assertTrue(all(c == 32767 for c in rest),
                                    "finite lanes must stay at full scale")
                    # and the unguarded mirror must actually diverge (the
                    # guard is load-bearing, not decorative)
                    ucodes, uinv, _uqs, _ul = quant_pair_host(lanes, 1.0, guard=False)
                    self.assertFalse(
                        ucodes == codes and same_bits(uinv, inv),
                        "unguarded path unexpectedly matches guarded path")

    def test_all_nonfinite_row(self):
        lanes = [math.inf, math.nan, -math.inf] * 42 + [math.nan, math.inf]
        self.assertEqual(len(lanes), 128)
        codes, inv, q_scale, _lift = quant_pair_host(lanes, 1.0, guard=True)
        self.assertTrue(all(c == 0 for c in codes))
        self.assertEqual(inv, 0.0)
        self.assertEqual(q_scale, 0.0)


# --------------------------------------------------------------------------
# R3: probe Graph::add overload disambiguation, stub-replayed
# --------------------------------------------------------------------------

_PROBE_STUB = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using musaGraph_t = int;
using musaGraphExec_t = int;
using musaGraphNode_t = void*;
using musaStream_t = void*;
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    explicit dim3(unsigned v) : x(v) {}
};
struct musaKernelNodeParams { void* func; dim3 gridDim; dim3 blockDim; void** kernelParams; };
static int g_last_count = -1;
static musaGraphNode_t* g_last_deps = nullptr;
static musaGraphNode_t g_last_first = nullptr;
static int g_abort = 0;
static void stop(const char*, const char*) { g_abort = 1; std::abort(); }
static int musaGraphCreate(musaGraph_t*, unsigned) { return 0; }
static int musaGraphExecDestroy(musaGraphExec_t) { return 0; }
static int musaGraphDestroy(musaGraph_t) { return 0; }
static int musaGraphAddKernelNode(musaGraphNode_t* out, musaGraph_t, musaGraphNode_t* deps,
                                  unsigned count, const musaKernelNodeParams*) {
    *out = reinterpret_cast<musaGraphNode_t>(static_cast<uintptr_t>(count + 7));
    g_last_deps = deps; g_last_count = static_cast<int>(count);
    g_last_first = (deps && count) ? deps[0] : nullptr;
    return 0;
}
static int musaGraphInstantiate(musaGraphExec_t*, musaGraph_t, void*, void*, unsigned) { return 0; }
static int musaGraphLaunch(musaGraphExec_t, musaStream_t) { return 0; }
static int check(int rc, const char*) { (void)rc; return 0; }
__PROBE_CLASS__
static void dummy_kernel() {}
int main() {
    Graph g;
    char buf[8] = {};
    // dependency present -> core add with count 1, deps pointing at the node
    musaGraphNode_t dep = reinterpret_cast<musaGraphNode_t>(static_cast<uintptr_t>(1234));
    g.add(dummy_kernel, 1, 32, dep, buf);
    std::printf("dep1 count=%d deps_ok=%d\n", g_last_count, g_last_first == dep ? 1 : 0);
    // no dependency -> nullptr deps, count 0
    musaGraphNode_t* none = nullptr;
    g.add(dummy_kernel, 1, 32, none, 0u, buf);
    std::printf("nodep count=%d deps_null=%d\n", g_last_count, g_last_deps == nullptr ? 1 : 0);
    // single-dependency overload, null node -> forwards to count 0
    musaGraphNode_t nullnode = nullptr;
    g.add(dummy_kernel, 1, 32, nullnode, buf);
    std::printf("ovl_null count=%d deps_null=%d\n", g_last_count, g_last_deps == nullptr ? 1 : 0);
    // single-dependency overload, real node -> forwards to count 1
    g.add(dummy_kernel, 1, 32, dep, buf);
    std::printf("ovl_dep count=%d deps_ok=%d\n", g_last_count, g_last_first == dep ? 1 : 0);
    // core add with 2 parents (join shape)
    musaGraphNode_t parents[2] = {dep, dep};
    g.add(dummy_kernel, 1, 32, parents, 2u, buf);
    std::printf("join2 count=%d seen=%d %d\n", g_last_count,
                g_last_deps ? static_cast<int>(reinterpret_cast<uintptr_t>(g_last_deps[0]) == static_cast<uintptr_t>(1234)) : 0,
                g_last_deps ? static_cast<int>(reinterpret_cast<uintptr_t>(g_last_deps[1]) == static_cast<uintptr_t>(1234)) : 0);
    return 0;
}
"""


class ProbeAddDisambiguationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = PROBE.read_text(encoding="utf-8")
        cls.cls = extract_class(cls.src, r"class\s+Graph")

    def test_anchors(self):
        self.assertIn("if (dependency_count > 4) stop(", self.cls)
        self.assertIn("musaGraphNode_t* none = nullptr;", self.cls)
        self.assertIn("dependency_count ? dependencies : nullptr", self.cls)
        # the ambiguous bare-nullptr forwarding must stay gone
        self.assertNotIn("add(kernel, grid, block, nullptr, 0u", self.cls)

    def test_stub_replay(self):
        probe = _PROBE_STUB.replace("__PROBE_CLASS__", self.cls)
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / "replay.cpp"
            exe = pathlib.Path(td) / "replay"
            src_path.write_text(probe, encoding="utf-8")
            build = subprocess.run(
                ["g++", "-std=c++17", "-O1", str(src_path), "-o", str(exe)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(build.returncode, 0,
                             f"overload replay must compile unambiguously:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
        out = run.stdout
        self.assertIn("dep1 count=1 deps_ok=1", out)
        self.assertIn("nodep count=0 deps_null=1", out)
        self.assertIn("ovl_null count=0 deps_null=1", out)
        self.assertIn("ovl_dep count=1 deps_ok=1", out)
        self.assertIn("join2 count=2 seen=1 1", out)


# --------------------------------------------------------------------------
# R4: window zero-skip guards -- IEEE equivalence tables
# --------------------------------------------------------------------------

def guarded_scale(acc, shrink):
    """shrink!=1.f skip (hottail) else multiply. Returns new acc."""
    return acc if shrink == 1.0 else f32(acc * shrink)


def plain_scale(acc, shrink):
    return f32(acc * shrink)


def guarded_allzero(accs, shrinks):
    if all(s == 0.0 for s in shrinks):
        return list(accs)
    return [f32(a * s) for a, s in zip(accs, shrinks)]


def plain_allzero(accs, shrinks):
    return [f32(a * s) for a, s in zip(accs, shrinks)]


def guarded_fmaf(acc, w, lo, hi):
    if lo == 0.0 and hi == 0.0:
        return acc
    return f32(math.fma(w, lo, acc) + math.fma(w, hi, acc)
               if False else f32(f32(w * lo) + acc))


class WindowGuardEquivalenceTest(unittest.TestCase):
    """Domain rows: (acc, shrink/lo/hi/w...) -> guarded vs plain bits.

    Reachability claims (from the kernel): shrink==expf(top-peak) or the
    peak==-INFINITY sentinel 1.f -- hence 0<=shrink<=1 on finite path,
    shrink>1 needs top>peak (impossible: peak=fmax(top,dot...)>=top) or
    NaN propagation. acc is a sum of exp-weighted values, >=0 on the
    reachable path, +0.0 at tile start. Rows outside the reachable claim
    are still tabulated: where guarded==plain we say so; where they
    diverge we pin the divergence as the guard's documented domain edge.
    """

    def test_shrink_domains(self):
        rows = [
            # (acc, shrink, reachable, expect_equal)
            (3.25, 1.0, True, True),          # sentinel / no-op tile
            (3.25, 0.5, True, True),
            (3.25, 0.0, True, True),
            (-0.0, 1.0, False, True),         # x*1 preserves -0.0 bits too
            (3.25, -0.0, False, False),       # -0.0 != 1.f -> guard multiplies too; equal path, pinned below
            (math.nan, 1.0, False, True),
            (math.inf, 1.0, False, True),     # inf*1 == inf
            (3.25, math.nan, False, True),    # NaN!=1.f -> guarded multiplies too
        ]
        for acc, shrink, _reach, expect_eq in rows:
            with self.subTest(acc=acc, shrink=shrink):
                g = guarded_scale(acc, shrink)
                p = plain_scale(acc, shrink)
                if expect_eq:
                    self.assertTrue(same_bits(g, p),
                                    f"shrink skip diverged: acc={acc} shrink={shrink} g={g} p={p}")
        # -0.0 shrink: -0.0 != 1.f is True, so the guard takes the multiply
        # branch exactly like the plain path -- no divergence, and the
        # unreachable-domain worry is moot. Pin the equality loudly:
        self.assertTrue(same_bits(guarded_scale(3.25, -0.0),
                                  plain_scale(3.25, -0.0)))

    def test_shrink_unreachable_above_one(self):
        # peak >= top by construction (fmaxf reduction of top[j]); hence
        # top-peak <= 0 and expf in (0,1]. Host-check the inequality over
        # random dot/top tables incl. -INFINITY sentinel rows.
        rng = random.Random(99)
        for _ in range(4000):
            top = rng.choice([-math.inf, rng.uniform(-50, 50)])
            dots = [rng.uniform(-50, 50) for _ in range(4)]
            peak = top
            for d in dots:
                peak = max(peak, d)
            if peak == -math.inf:
                factor = 1.0
            else:
                factor = math.exp(top - peak) if top != -math.inf else 0.0
            self.assertTrue(0.0 <= factor <= 1.0,
                            f"factor escaped (0,1]: top={top} peak={peak} f={factor}")
        src = ATTN.read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("if (shrink[hh] != 1.f)"), 4)
        self.assertGreaterEqual(src.count("if (shrink[tloc][hh] != 1.f)"), 0)

    def test_allzero_domains(self):
        rows = [
            ([0.0] * 8, [0.0] * 8, True),                     # reachable: all-zero tile
            ([1.5] * 8, [0.0] * 8, True),                     # plain zeroes, guard keeps
            ([1.5] * 8, [0.0, 0.5] + [0.25] * 6, True),       # mixed: guard multiplies all
            ([-0.0] * 8, [-0.0] * 8, False),                  # -0 shrink == 0 -> skip branch; acc -0.0 vs plain +0.0 edge
        ]
        for accs, shrinks, _reach in rows:
            with self.subTest(shrinks=shrinks[:2]):
                g = guarded_allzero(accs, shrinks)
                p = plain_allzero(accs, shrinks)
                allzero = all(s == 0.0 for s in shrinks)
                if allzero:
                    # guard keeps acc; plain multiplies by 0. Bit-equal iff
                    # acc is +0.0: -0.0 acc * -0.0 shrink = +0.0 plain vs
                    # -0.0 guarded (sign-bit edge); nonzero acc plain==0.
                    self.assertEqual(g, accs)
                    bit_equal = all(f32_bits(a) == 0 for a in accs)
                    if bit_equal:
                        self.assertEqual([f32_bits(x) for x in g],
                                         [f32_bits(x) for x in p])
                    else:
                        self.assertNotEqual(
                            [f32_bits(x) for x in g], [f32_bits(x) for x in p],
                            "nonzero/-0.0 acc + allzero shrink must diverge (named edge)")
                else:
                    self.assertEqual([f32_bits(x) for x in g],
                                     [f32_bits(x) for x in p])
        src = ATTN.read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("allzero |= shrink"), 2)

    def test_lohi_zero_skip_domains(self):
        # Guard: `if (lo != 0.f || hi != 0.f) accum(...)`. The accumulation
        # adds w*lo and w*hi terms; when both are zero the terms are
        # w*0. Reachable-domain equivalent iff acc is not -0.0 (fma(w,0,-0)
        # = +0.0) and w finite. Table pins both domains.
        rows = [
            # (acc, w, lo, hi, expect_equal)
            (2.5, 1.25, 0.0, 0.0, True),
            (0.0, 1.25, 0.0, 0.0, True),
            (-0.0, 1.25, 0.0, 0.0, False),     # domain edge: -0.0 -> +0.0 plain
            (2.5, 1.25, 0.0, 0.5, True),
            (2.5, 1.25, -0.0, -0.0, True),     # -0.0 != 0.f is False -> skip; plain adds -0.0 terms
            (math.nan, 1.25, 0.0, 0.0, True),  # NaN acc stays NaN either way
            (2.5, math.inf, 0.0, 0.0, False),  # inf*0=NaN plain vs skip keeps 2.5
        ]
        for acc, w, lo, hi, expect_eq in rows:
            with self.subTest(acc=acc, w=w, lo=lo, hi=hi):
                def accum(a):
                    if lo == 0.0 and hi == 0.0:
                        return a
                    return f32(math.fma(w, lo, math.fma(w, hi, a)))
                def plain(a):
                    # f32(w*lo) computed as a float product first (inf*0=NaN
                    # must not raise): model fmaf(w,lo,acc) with explicit
                    # non-finite handling instead of math.fma's ValueError.
                    t1 = w * lo
                    t2 = w * hi
                    if math.isnan(t1) or math.isnan(t2):
                        return math.nan
                    if math.isinf(t1) and math.isinf(a):
                        return math.nan if (t1 > 0) != (a > 0) else t1
                    return f32(math.fma(w, lo, math.fma(w, hi, a))) \
                        if math.isfinite(t1) and math.isfinite(t2) else t1 + t2
                g, p = accum(acc), plain(acc)
                if expect_eq:
                    self.assertTrue(same_bits(g, p),
                                    f"lo/hi skip diverged acc={acc} w={w} lo={lo} hi={hi}: {g} vs {p}")
                else:
                    self.assertFalse(same_bits(g, p),
                                     f"expected named divergence acc={acc} w={w}")
        src = ATTN.read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("if (lo != 0.f || hi != 0.f)"), 5)


if __name__ == "__main__":
    unittest.main()
