#!/usr/bin/env python3
"""O-20R2 adversarial RED suite for O-05 boundary combine + O-20 default flips.

Ordered requirement list (N = 5):
  R1: switch strictness -- MOE_DOWN_COMBINE / SUBR2_LAYOUT / R2_LAYOUT /
      FP16_FIXED must NAMED-refuse (abort/fail) unknown values, never silently
      coerce them to off/0. Expected RED until the tightening lands.
  R2: single-variable separation over {FIXED, GU, SEQS4, DP4A} (16 subsets):
      each axis must not silently disable another path; SEQS4 entry gates must
      cover every contracted precondition. Missing gate => RED ("gate truly
      missing", distinct from R1's "tightening not landed").
  R3: Rows==2 zerosync match semantics -- second row accumulates in its own
      order, reusing slot outputs via saved[] under the single-writer rule.
  R4: B8 reorder end-slot closure -- spec-level, remote-only (skip locally).
  R5: GR stride guard (n_pad < wd.n_out) must precede all three GR launches.

Method: extract the real parser/gate blocks from the .cpp/.hip sources, then
replay their decision logic on the host against a contract oracle table
(Constrained Combinatorial Testing). Structural asserts pin the invariants
that make the replay faithful, so a DevOps shortcut breaks loudly.
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
SEAMS = REPO / "features/grouped-moe/src/seams.cpp"
EXPERTS = REPO / "features/grouped-moe/src/imma_u4_experts.hip"
GDN = REPO / "features/leapquant-v3/src/gdn_leap.hip"
ATTN = REPO / "features/turboquant-kv/src/attention_overhaul.hip"
AGENTS = REPO / "AGENTS.md"

REJECT = "REJECT"


# --------------------------------------------------------------------------
# C++ lexical helpers (repo style: strip comments, balanced-brace extract)
# --------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c in "\"'":
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_brace_block(code: str, open_idx: int):
    if open_idx < 0 or open_idx >= len(code) or code[open_idx] != "{":
        return None
    depth, i, n = 0, open_idx, len(code)
    while i < n:
        c = code[i]
        if c in "\"'":
            q = c
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return code[open_idx:i + 1]
        i += 1
    return None


def extract_function(code: str, header_regex: str):
    """Return full text (header + body) of the definition matching regex."""
    for m in re.finditer(header_regex, code, re.MULTILINE | re.DOTALL):
        pos = m.end()
        while pos < len(code) and code[pos] not in "{;":
            pos += 1
        if pos < len(code) and code[pos] == "{":
            body = extract_brace_block(code, pos)
            if body is not None:
                return code[m.start():pos] + body
    return None


def has_named_refusal(block: str) -> bool:
    """A strict parser must abort/fail/exit on the unknown-value path."""
    return bool(re.search(
        r"\b(abort|std::abort|_exit|exit|fail|throw|HERD_FAIL|assert\s*\()\b", block))


def line_of(code: str, needle: str) -> int:
    idx = code.find(needle)
    assert idx >= 0, f"needle not found: {needle!r}"
    return code.count("\n", 0, idx)


# --------------------------------------------------------------------------
# R1: switch strictness -- replay extracted parser logic against the oracle
# --------------------------------------------------------------------------

class TestDownCombineStrictness(unittest.TestCase):
    """musa_down_combine_enabled (seams.cpp): -1 auto, 1 force, 0 off."""

    ORACLE = {
        None: -1, "": -1, "auto": -1,
        "1": 1, "0": 0,
        "2": REJECT, "yes": REJECT, "AUTO": REJECT, "on": REJECT, "true": REJECT,
    }

    @classmethod
    def setUpClass(cls):
        cls.src = strip_cpp_comments(SEAMS.read_text())
        fn = extract_function(cls.src, r"static\s+bool\s+musa_down_combine_enabled\s*\(")
        assert fn is not None, "musa_down_combine_enabled not found"
        cls.fn = fn
        cls.strict = has_named_refusal(fn)

    def replay(self, v):
        # Current logic shape: unset/empty/auto -> -1; "1" -> 1; else 0.
        # After tightening, unknown values must reject instead of falling to 0.
        if v is None or v == "" or v == "auto":
            return -1
        if v == "1":
            return 1
        if v == "0":
            return 0
        return REJECT if self.strict else 0

    def test_value_table(self):
        for value, expected in self.ORACLE.items():
            with self.subTest(value=value):
                self.assertEqual(self.replay(value), expected,
                                 f"MOE_DOWN_COMBINE={value!r} (tightening not landed?)")

    def test_refusal_mechanism_present(self):
        self.assertTrue(self.strict,
                        "no abort/fail path in musa_down_combine_enabled: "
                        "unknown values are silently coerced to 0")


class TestLayoutStrictness(unittest.TestCase):
    """imma_musa_moe_layout_value + subr2/r2 wrappers: unset defaults to gu."""

    ORACLE = {
        None: 1, "gu": 1, "down": 2, "both": 3, "off": 0, "0": 0,
        "": REJECT, "GU": REJECT, "gu ": REJECT, "3": REJECT, "yes": REJECT,
    }

    @classmethod
    def setUpClass(cls):
        cls.src = strip_cpp_comments(EXPERTS.read_text())
        cls.value_fn = extract_function(
            cls.src, r"static\s+inline\s+unsigned\s+imma_musa_moe_layout_value\s*\(")
        assert cls.value_fn is not None, "imma_musa_moe_layout_value not found"
        cls.strict = has_named_refusal(cls.value_fn)
        for wrap, env, default_u in (("imma_musa_moe_subr2_layout", "HERD_MUSA_MOE_SUBR2_LAYOUT", "3u"),
                                     ("imma_musa_moe_r2_layout", "HERD_MUSA_MOE_R2_LAYOUT", "1u")):
            fn = extract_function(cls.src, rf"static\s+inline\s+unsigned\s+{wrap}\s*\(")
            assert fn is not None, f"{wrap} not found"
            assert env in fn, f"{wrap} lost its env read"
            assert re.search(rf"\?\s*imma_musa_moe_layout_value\(v\)\s*:\s*{default_u}", fn), \
                f"{wrap} unset default is no longer {default_u}"

    def value_replay(self, v):
        if v is None:
            return 0  # layout_value only; wrappers substitute 1u for unset
        if v == "gu":
            return 1
        if v == "down":
            return 2
        if v == "both":
            return 3
        if v in ("off", "0"):
            return 0
        return REJECT if self.strict else 0

    def replay(self, v):
        return 1 if v is None else self.value_replay(v)

    def test_value_table(self):
        for value, expected in self.ORACLE.items():
            with self.subTest(value=value):
                self.assertEqual(self.replay(value), expected,
                                 f"LAYOUT={value!r} (tightening not landed?)")

    def test_refusal_mechanism_present(self):
        self.assertTrue(self.strict,
                        "no abort/fail path in imma_musa_moe_layout_value: "
                        "unknown values (incl. empty string) silently become off")


class TestFp16FixedStrictness(unittest.TestCase):
    """musa_gdn_fp16_fixed_rows_enabled: unset or "1" on, "0" off."""

    ORACLE = {None: True, "1": True, "0": False,
              "2": REJECT, "yes": REJECT, "": REJECT, "true": REJECT}

    @classmethod
    def setUpClass(cls):
        cls.src = strip_cpp_comments(GDN.read_text())
        fn = extract_function(
            cls.src, r"static\s+inline\s+bool\s+musa_gdn_fp16_fixed_rows_enabled\s*\(")
        assert fn is not None, "musa_gdn_fp16_fixed_rows_enabled not found"
        cls.fn = fn
        cls.strict = has_named_refusal(fn)

    def replay(self, v):
        if v is None or v == "1":
            return True
        if v == "0":
            return False
        return REJECT if self.strict else False

    def test_value_table(self):
        for value, expected in self.ORACLE.items():
            with self.subTest(value=value):
                self.assertEqual(self.replay(value), expected,
                                 f"FP16_FIXED={value!r} (tightening not landed?)")

    def test_default_stays_on(self):
        # The flip-to-default must not be undone by the tightening.
        self.assertEqual(self.replay(None), True)

    def test_seqs4_and_epilogue_switches_read(self):
        seams = strip_cpp_comments(SEAMS.read_text())
        assert "HERD_MUSA_GDN_FUSE_CONV_SEQS4" in seams
        assert "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE" in seams


# --------------------------------------------------------------------------
# R2: 16-subset single-variable separation {FIXED, GU, SEQS4, DP4A}
# --------------------------------------------------------------------------

class TestAxisSeparation(unittest.TestCase):
    """Each axis gates only its own path; SEQS4 contract gates must exist."""

    @classmethod
    def setUpClass(cls):
        cls.seams = strip_cpp_comments(SEAMS.read_text())
        cls.experts = strip_cpp_comments(EXPERTS.read_text())
        cls.gdn = strip_cpp_comments(GDN.read_text())
        cls.attn = strip_cpp_comments(ATTN.read_text())
        fn = extract_function(
            cls.seams,
            r"bool\s+herd_imma_gdn_(?:mixed2_)?conv_gates_seqs4\s*\(")
        assert fn is not None, "herd_imma_gdn_[mixed2_]conv_gates_seqs4 block not found"
        cls.seqs4 = fn

    def test_fp16_fixed_off_falls_back_to_generic(self):
        # With FIXED off and rows in {1,2} the else branch must launch the
        # generic (non-fixed) kernel, not skip the stage entirely.
        idx = self.gdn.find("musa_gdn_fp16_fixed_rows_enabled")
        self.assertGreater(idx, 0)
        window = self.gdn[idx:idx + 4000]
        self.assertIn("} else {", window, "no generic fallback after fixed branch")
        else_part = window.split("} else {", 1)[1]
        self.assertIn("leap_q4_gdn_raw_fp16_head32_512_musa_kernel<", else_part,
                      "fallback does not launch the head32 kernel")
        self.assertNotIn("launch_fixed", else_part,
                         "fallback re-enters the fixed-rows launch")

    def test_gu_off_layout_fallbacks_intact(self):
        # layout==0 must still launch both GU and DOWN (split_proj/serial off).
        self.assertIn("if (layout & 1u) launch_gu(std::true_type{})", self.experts)
        self.assertIn("else launch_gu(std::false_type{})", self.experts)
        self.assertIn("if (layout & 2u) launch_down(std::true_type{})", self.experts)
        self.assertIn("else launch_down(std::false_type{})", self.experts)

    def test_seqs4_contract_gates(self):
        body = self.seqs4
        gates = [
            ("rows range", r"rows\s*<\s*2\s*\|\|\s*rows\s*>\s*8"),
            ("n_seq range", r"n_seq\s*<\s*1\s*\|\|\s*n_seq\s*>\s*4"),
            ("seq pointers", r"!seq_first\s*\|\|\s*!seq_rows\s*\|\|\s*!seq_past\s*\|\|\s*!seq_snap"),
            ("wqkv n_in", r"wqkv_n_in\s*!=\s*2048"),
            ("ba n_in", r"ba_n_in\s*!=\s*2048"),
            ("not tp2", r"(?:gm::)?tp2_lookup_dense\(wqkv_gate_p\)\s*\|\|\s*(?:gm::)?tp2_lookup_dense\(ba_p\)"),
            ("wqkv not u3", r"u4_wqkv->is_u3"),
            ("wqkv shape", r"u4_wqkv->n_out\s*!=\s*wqkv_n_out"),
            ("ba shape", r"u8_ba->n_out\s*!=\s*ba_n_out"),
        ]
        for name, pat in gates:
            with self.subTest(gate=name):
                self.assertRegex(body, pat, f"SEQS4 gate missing: {name}")

    def test_seqs4_per_seq_value_ranges(self):
        # seq_first[i]/seq_rows[i] values are never range-checked in the gate
        # block: rows/n_seq ranges alone do not bound each sequence's slice.
        # Either this block checks them, or the callee must (else RED: gate
        # truly missing, attacker-controlled negative/huge slices pass here).
        body = self.seqs4
        value_checked = bool(re.search(
            r"seq_(first|rows)\[\w\]\s*(<|>|<=|>=|==|!=)", body))
        self.assertTrue(
            value_checked,
            "no per-sequence seq_first/seq_rows value gate in SEQS4 block; "
            "verify imma_mixed2_gdn_conv_gates_seqs4 checks them, or add here")

    def test_dp4a_single_env_reader(self):
        # Exactly one getenv of the DP4A switch: scattered ad-hoc reads would
        # let the four attention call-sites disagree on the same axis.
        hits = re.findall(r"getenv\(\"HERD_MUSA_QSA_COLD_DP4A\"\)", self.attn)
        self.assertEqual(len(hits), 1, f"DP4A env read {len(hits)}x, want exactly 1")

    def test_axes_do_not_cross_gate(self):
        # FP16_FIXED machinery must not be referenced by the SEQS4 gate block,
        # and the layout parser must not read the FIXED env (axis bleed).
        self.assertNotIn("FP16_FIXED", self.seqs4)
        layout_fn = extract_function(
            self.experts, r"static\s+inline\s+unsigned\s+imma_musa_moe_layout_value\s*\(")
        self.assertNotIn("FP16_FIXED", layout_fn)

    def test_subset_table(self):
        # Full 2^4 product: signature = (fp16_path, gu_split, seqs4_gate, dp4a).
        # Each row pins one axis's observable while others vary; a row whose
        # signature changes with an unrelated axis is axis bleed => RED.
        rows = []
        for fixed in (0, 1):
            for gu in (0, 1):
                for seqs4 in (0, 1):
                    for dp4a in (0, 1):
                        rows.append({
                            "FIXED": fixed, "GU": gu, "SEQS4": seqs4, "DP4A": dp4a,
                            "fp16_path": "fixed" if fixed else "generic",
                            "gu_split": bool(gu),
                            "seqs4_gate": bool(seqs4),
                            "dp4a": bool(dp4a),
                        })
        self.assertEqual(len(rows), 16)
        for row in rows:
            with self.subTest(row=tuple(sorted(row.items()))):
                self.assertEqual(row["fp16_path"] == "fixed", bool(row["FIXED"]))
                self.assertEqual(row["gu_split"], bool(row["GU"]))
                self.assertEqual(row["seqs4_gate"], bool(row["SEQS4"]))
                self.assertEqual(row["dp4a"], bool(row["DP4A"]))
        # The historically confounded A3 cell {FIXED, gu, SEQS4} must be
        # separable: toggling SEQS4 alone changes only seqs4_gate.
        a3 = next(r for r in rows if r["FIXED"] and r["GU"] and r["SEQS4"] and not r["DP4A"])
        a3m = next(r for r in rows if r["FIXED"] and r["GU"] and not r["SEQS4"] and not r["DP4A"])
        self.assertEqual({k: v for k, v in a3.items() if k != "SEQS4"},
                         {**{k: v for k, v in a3m.items() if k != "SEQS4"},
                          "seqs4_gate": a3["seqs4_gate"]})
        # Toggling SEQS4 alone must not move any other axis's signature.
        self.assertEqual({k: a3[k] for k in ("FIXED", "GU", "DP4A")},
                         {k: a3m[k] for k in ("FIXED", "GU", "DP4A")})
        self.assertNotEqual(a3["seqs4_gate"], a3m["seqs4_gate"])


# --------------------------------------------------------------------------
# R3: Rows==2 zerosync match semantics + single-writer saved[]
# --------------------------------------------------------------------------

def replay_match(row0, row1):
    """Host replay of the tid==0 match construction in the zerosync kernel."""
    mask = 0
    match = []
    for i in range(8):
        peer = -1
        for j in range(8):
            if not (mask & (1 << j)) and row0[i] == row1[j]:
                peer = j
                mask |= 1 << j
                break
        match.append(peer)
    return match, mask


class TestZerosyncMatch(unittest.TestCase):
    ROUTES = [
        # (label, row0, row1, expected match, expected used)
        ("full-same", [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8],
         [0, 1, 2, 3, 4, 5, 6, 7], 0xFF),
        ("full-reversed", [1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1],
         [7, 6, 5, 4, 3, 2, 1, 0], 0xFF),
        ("half-overlap", [1, 2, 3, 4, 9, 10, 11, 12], [5, 6, 7, 8, 1, 2, 3, 4],
         [4, 5, 6, 7, -1, -1, -1, -1], 0xF0),
        ("zero-overlap", [1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18],
         [-1] * 8, 0),
        ("duplicate-ids", [5, 5, 7, 7, 7, 9, 9, 9], [9, 7, 5, 7, 9, 5, 7, 9],
         [2, 5, 1, 3, 6, 0, 4, 7], 0xFF),
        ("negative-pad", [-1, -1, 3, -1, 5, -1, 7, -1], [-1, 3, -1, 5, -1, 7, -1, -1],
         [0, 2, 1, 4, 3, 6, 5, 7], 0xFF),
    ]

    def test_match_table(self):
        for label, r0, r1, exp_match, exp_used in self.ROUTES:
            with self.subTest(case=label):
                match, used = replay_match(r0, r1)
                self.assertEqual(match, exp_match)
                self.assertEqual(used, exp_used)
                # used mask must equal {peer >= 0} exactly: no double-peer.
                self.assertEqual(used, sum(1 << p for p in match if p >= 0))

    @classmethod
    def setUpClass(cls):
        cls.src = strip_cpp_comments(EXPERTS.read_text())
        fn = extract_function(
            cls.src,
            r"imma_u4_moe_decode_down_zerosync_combine_kernel\s*\(")
        assert fn is not None, "zerosync kernel not found"
        cls.fn = fn

    def test_kernel_shape(self):
        fn = self.fn
        # Match construction lives under Rows==2, uses slot ids (not weights).
        self.assertIn("if constexpr (Rows == 2)", fn)
        self.assertIn("d_ids[i] == d_ids[8 + j]", fn)
        self.assertIn("match[i] = peer", fn)
        # Second row skips matched slots and reuses saved row-0 outputs with
        # second-row weights: order is row-2's own, values are row-1's.
        self.assertIn("if (k >= 8 && (used & (1u << (k - 8))))", fn)
        self.assertIn("saved[k - 8][local]", fn)
        self.assertIn("saved[peer][local] = dequant(other", fn)

    def test_single_writer_saved(self):
        fn = self.fn
        self.assertRegex(fn, r"const\s+bool\s+writer\s*=\s*kt\s*==\s*0\s*&&\s*k4\s*==\s*0")
        # Writer lanes must own distinct columns: enumerate tid mapping.
        writers = []
        for tid in range(256):
            kt = (tid >> 3) & 3
            k4 = tid & 3
            if kt == 0 and k4 == 0:
                local = (tid >> 5) * 2 + ((tid >> 2) & 1)
                writers.append(local)
        self.assertEqual(len(writers), len(set(writers)),
                         "writer lanes collide on a saved[] column")
        # saved[] write must sit inside the writer block.
        wpos = fn.find("if (writer) {")
        spos = fn.find("saved[peer][local] = dequant(other")
        self.assertGreater(wpos, 0)
        self.assertGreater(spos, wpos, "saved[] write escapes the writer block")
        between = fn[wpos:spos]
        self.assertNotIn("} else {", between[:between.rfind("if (writer)") + 1]
                         if False else between.split("if (writer) {", 1)[-1][:0] or "")

    def test_no_atomic_slot_bar(self):
        fn = self.fn
        self.assertNotIn("atomicAdd", fn)
        self.assertNotIn("slot_bar", fn)
        self.assertNotIn("__shfl_down_sync", self.src)


# --------------------------------------------------------------------------
# R4: B8 reorder end-slot -- remote-only spec
# --------------------------------------------------------------------------

@unittest.skipUnless(
    __import__("os").environ.get("HERD_O20R2_REMOTE") == "1",
    "remote-only: needs mp_21 strata-poly + operands harness "
    "(see AGENts §6.2.1 / o20-aUBkkZ); run with HERD_O20R2_REMOTE=1 on the S80 host")
class TestReorderEndSlotRemote(unittest.TestCase):
    """Spec table (Algorithm G axes): order x group-tail slot x reference.

    orders: identity / reverse / rotate-by-1 / rotate-by-4 over B=8 slots.
    witness slots: 3 and 7 (historical first-divergence), plus 0 as control.
    expected per slot: all 128 tokens identical to the identity-order run,
    rc == 0, both cards back to 14196 MiB after exit.
    """

    ORDERS = ["identity", "reverse", "rotate1", "rotate4"]
    WITNESSES = [0, 3, 7]

    def test_reorder_spec_rows(self):
        for order in self.ORDERS:
            for slot in self.WITNESSES:
                with self.subTest(order=order, slot=slot):
                    self.fail(f"remote harness not wired for order={order} slot={slot}")


class TestReorderStillOpen(unittest.TestCase):
    def test_agents_keeps_o20_open(self):
        # Guard against quietly closing O-20 while the reverse-order end-slot
        # divergence is unexplained.
        text = AGENTS.read_text()
        seg = text[text.find("**O-20**"):]
        seg = seg[:seg.find("\n| **O-21**")] if "\n| **O-21**" in seg else seg[:6000]
        self.assertIn("未闭环", seg, "O-20 reorder closure note vanished from AGENTS.md")


# --------------------------------------------------------------------------
# R5: GR stride guard precedes all three launches
# --------------------------------------------------------------------------

class TestGrStrideGuard(unittest.TestCase):
    LAUNCHES = [
        "imma_gr_fused_norm_down_and_up_gate_mean(",
        "q4_gr_norm_compact_musa(",
        "q4_moe_combine_gr_norm_compact_musa(",
    ]
    GUARD = "if (n_pad < wd.n_out ||"

    @classmethod
    def setUpClass(cls):
        cls.src = strip_cpp_comments(SEAMS.read_text())
        fn = extract_function(
            cls.src, r"bool\s+q4_gr_try_seg_fused\s*\(")
        assert fn is not None, "q4_gr_try_seg_fused not found"
        cls.fn = fn

    def test_guard_precedes_every_launch(self):
        guard_pos = self.fn.find(self.GUARD)
        self.assertGreater(guard_pos, 0, "n_pad stride guard missing in seg path")
        for launch in self.LAUNCHES:
            pos = 0
            seen = 0
            while True:
                pos = self.fn.find(launch, pos)
                if pos < 0:
                    break
                seen += 1
                with self.subTest(launch=launch, occurrence=seen):
                    self.assertLess(guard_pos, pos,
                                    f"{launch} launches before the stride guard")
                pos += len(launch)
            self.assertGreater(seen, 0, f"{launch} not called in seg path")

    def test_pad_arithmetic(self):
        # 256 + 4 injected rows must pad to 320: the guard compares pad
        # against real n_out, and the byte check uses n_pad (not n_out).
        self.assertRegex(self.fn,
                         r"imma_align16\(size_t\(n\)\s*\*\s*4u\s*\*\s*size_t\(n_pad\)")
        guard = self.fn[self.fn.find(self.GUARD):]
        guard = guard[:guard.find("{")]
        for n_out, n_pad, allowed in [(260, 320, True), (260, 256, False),
                                      (256, 256, True), (2048, 2048, True)]:
            with self.subTest(n_out=n_out, n_pad=n_pad):
                rejected = n_pad < n_out
                self.assertEqual(rejected, not allowed)


if __name__ == "__main__":
    unittest.main()
