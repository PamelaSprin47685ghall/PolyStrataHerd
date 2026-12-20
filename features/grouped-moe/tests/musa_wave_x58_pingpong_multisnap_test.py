#!/usr/bin/env python3
"""Wave X58 Lever A: Decouple use_pingpong from use_multi_snap / b2_suffix_mtp_ready.

Contracts (0-ULP strict parity & multi-snap coherence):
  R1: `use_pingpong` gate in seams.cpp must NOT hard-forbid `!use_multi_snap`.
  R2: `keep_gpu0`, `keep_gpu1`, `keep_gpu1_main_only` must flip parity (`parity ^= 1u`)
      when `use_pingpong && S[size_t(idx)].wlen <= 2`, and fall back to multi-snap
      D2D restore when `wlen > 2`.
  R3: Before launching any beat with `wlen > 2` (or multi-snap write), if any active
      slot has `parity0 != 0` or `parity1 != 0`, `reconcile_pingpong_to_bank0()` must
      be invoked so active state returns to bank 0 (`state_`) and `snap` is free for
      multi-step snapshots.
  R4: 200-beat mixed-window state machine oracle + 3 adversarial mutants.
"""
from __future__ import annotations

import pathlib
import random
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"

def extract_function_window(src: str, anchor: str, span: int = 1600) -> str:
    idx = src.find(anchor)
    assert idx >= 0, f"anchor not found: {anchor}"
    return src[idx : idx + span]

def simulate_pingpong_multisnap(
    beats: list[tuple[int, int]],
    *,
    mutate_skip_reconcile: bool = False,
    mutate_flip_on_wlen3: bool = False,
    mutate_forget_clear_parity: bool = False,
) -> tuple[bool, str]:
    """200-beat 0-ULP state oracle for 2-bank ping-pong + multi-snap (wlen 2..6)."""
    # Ground truth state token sequence
    ref_state = [0]
    # Hardware model: bank0 = state_, bank1..bankK = snap[0..K-1]
    bank0 = [0]
    snaps: list[list[int] | None] = [None] * 6
    parity = 0  # 0 => active in bank0, 1 => active in snaps[0]

    for step, (wlen, kept) in enumerate(beats):
        assert 1 <= kept <= wlen <= 6
        if wlen > 2 and parity != 0:
            if not mutate_skip_reconcile:
                assert snaps[0] is not None
                bank0 = list(snaps[0])
                if not mutate_forget_clear_parity:
                    parity = 0

        # Active state read by main model
        cur_active = bank0 if parity == 0 else snaps[0]
        if cur_active != ref_state:
            return False, f"step {step} pre-read mismatch: cur={cur_active} ref={ref_state}"

        # Advance wlen tokens
        new_tokens = [step * 10 + i + 1 for i in range(wlen)]
        if wlen <= 2:
            # 1-step snap written to alt bank; active bank receives full wlen
            alt_state = list(cur_active) + [new_tokens[0]]
            full_state = list(cur_active) + new_tokens
            if parity == 0:
                snaps[0] = alt_state
                bank0 = full_state
            else:
                bank0 = alt_state
                snaps[0] = full_state
            if kept < wlen:
                parity ^= 1
        else:
            # Multi-snap writes snaps[0..wlen-2] (state after 1..wlen-1 tokens),
            # bank0 receives full wlen. If parity was still 1, snaps[0] gets clobbered!
            for k in range(1, wlen):
                snaps[k - 1] = list(cur_active) + new_tokens[:k]
            bank0 = list(cur_active) + new_tokens
            if kept < wlen:
                if mutate_flip_on_wlen3:
                    parity ^= 1
                else:
                    assert snaps[kept - 1] is not None
                    bank0 = list(snaps[kept - 1])

        ref_state = ref_state + new_tokens[:kept]
        post_active = bank0 if parity == 0 else snaps[0]
        if post_active != ref_state:
            return False, f"step {step} post-keep mismatch (wlen={wlen}, kept={kept}, parity={parity})"

    return True, "ok"

class TestWaveX58PingPongMultiSnap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_use_pingpong_allows_multi_snap(self) -> None:
        win = extract_function_window(self.src, "const bool use_pingpong =", 400)
        stmt = win.split(";", 1)[0]
        self.assertIn("musa_gdn_pingpong_enabled()", stmt)
        self.assertIn("musa_leapquant_rec_pingpong_ready()", stmt)
        self.assertNotIn(
            "!use_multi_snap",
            stmt,
            "R1: use_pingpong gate must not hard-forbid !use_multi_snap",
        )

    def test_r2_keep_helpers_gate_parity_flip_on_wlen_le_2(self) -> None:
        for fn_anchor in (
            "auto keep_gpu1_main_only = [&](int idx, int kept)",
            "auto keep_gpu0 = [&](int idx, int kept)",
            "auto keep_gpu1 = [&](int idx, int kept",
        ):
            win = extract_function_window(self.src, fn_anchor, 1100)
            self.assertRegex(
                win,
                r"if\s*\(\s*use_pingpong\s*&&\s*S\[size_t\(idx\)\]\.wlen\s*<=\s*2\s*\)",
                f"R2: {fn_anchor} must guard parity flip with `use_pingpong && S[size_t(idx)].wlen <= 2`",
            )

    def test_r3_reconcile_before_wlen_gt_2_launch(self) -> None:
        # Must call reconcile_pingpong_to_bank0() when launching a wlen > 2 window
        # (in addition to loop-exit cleanup).
        calls = list(re.finditer(r"reconcile_pingpong_to_bank0\s*\(", self.src))
        # Existing code defines reconcile_pingpong_to_bank0 and calls it at exit/fallback;
        # Wave X58 must guard wlen > 2 dispatch with reconcile_pingpong_to_bank0.
        guarded = re.search(
            r"(?:wlen\s*>\s*2|wlen\s*>=\s*3|use_multi_snap|want_wlen[34])[\s\S]{0,260}reconcile_pingpong_to_bank0\s*\(",
            self.src,
        )
        self.assertIsNotNone(
            guarded,
            f"R3: missing reconcile_pingpong_to_bank0() guard before wlen > 2 launch (total refs={len(calls)})",
        )

    def test_r4_oracle_200_beats_and_mutants(self) -> None:
        rng = random.Random(20261220)
        beats: list[tuple[int, int]] = []
        for i in range(200):
            if i % 7 == 0:
                w = rng.choice([3, 4, 6])
                k = rng.randint(1, w)
            else:
                w = 2
                k = rng.choice([1, 2])
            beats.append((w, k))

        ok, msg = simulate_pingpong_multisnap(beats)
        self.assertTrue(ok, f"Oracle failed: {msg}")

        for mutant_name, kwargs in (
            ("skip_reconcile", {"mutate_skip_reconcile": True}),
            ("flip_on_wlen3", {"mutate_flip_on_wlen3": True}),
            ("forget_clear_parity", {"mutate_forget_clear_parity": True}),
        ):
            m_ok, _ = simulate_pingpong_multisnap(beats, **kwargs)
            self.assertFalse(m_ok, f"Mutant {mutant_name} escaped oracle!")

if __name__ == "__main__":
    unittest.main()
