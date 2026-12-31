#!/usr/bin/env python3
"""Wave X63-D2 unit test: DRW2S2 kept_cur==4 (DRW7) & DRFT2 telemetry accounting."""

from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
PROF_HPP = ROOT / "features/grouped-moe/src/musa_bgen_profile.hpp"


def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    if idx < 0:
        raise AssertionError(f"anchor not found: {anchor}")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"opening brace not found after: {anchor}")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise AssertionError(f"unmatched brace for anchor: {anchor}")


class TestWaveX63Drw2s2K4AndDrft2Telemetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = SEAMS.read_text(encoding="utf-8")
        cls.prof = PROF_HPP.read_text(encoding="utf-8")

    def test_rows3_2step_invariants_and_bounds(self) -> None:
        fn = _extract_block(self.seams, "bool sym_pp_draft_rows3_2step_dev_embed_argmax(")
        self.assertIn("step_cap < 4", fn)
        self.assertIn("sym_pp_host_at(dev_idx, at_slot, 8u)", fn)
        self.assertIn("4u * e_row * sizeof(float)", fn)
        self.assertIn("8u * sizeof(long long)", fn)
        self.assertIn("e->turns(pos_keep1, 5, &turns_first) != nullptr", fn)
        self.assertIn("e->turn(pos_step1) != e->turn(pos_next) + 1", fn)
        self.assertIn("e->block_rows(pos_keep1, 3);", fn)
        self.assertIn("e->at_ = pb_guard.saved_at + 6;", fn)
        self.assertIn("e->r_ = pb_guard.saved_r + 3u * dh;", fn)
        self.assertIn("e->xn_ = pb_guard.saved_xn + 3u * e_row;", fn)
        self.assertIn("e->gr_inj_attn_ = pb_guard.saved_inj_attn + 3 * e->hc_;", fn)
        self.assertIn("e->block_attend(pos_next, 1);", fn)
        self.assertIn("/*src_at_row=*/3", fn)

    def test_graph_cache_key_uniqueness(self) -> None:
        keys = re.findall(r"wkey\.push_back\((0x[0-9A-Fa-f]+)\);", self.seams)
        self.assertIn("0x44525737", keys)
        # Verify DRW2..DRW7 are all distinct and present once in wkey.push_back.
        drw_keys = [k.lower() for k in keys if k.lower().startswith("0x4452573")]
        self.assertEqual(len(drw_keys), len(set(drw_keys)), f"duplicate DRW graph key: {drw_keys}")
        for expected in ("0x44525732", "0x44525733", "0x44525734", "0x44525735", "0x44525736", "0x44525737"):
            self.assertIn(expected, drw_keys)

    def test_try_drw2s2_dispatches_kept_cur_2_3_4(self) -> None:
        matches = list(re.finditer(r"const bool try_drw2s2 =(.*?);", self.seams, re.S))
        self.assertGreaterEqual(len(matches), 1)
        q4_1_matches = [m for m in matches if "q4_1 && e1->draft_" in m.group(1)]
        self.assertEqual(len(q4_1_matches), 1, "expected exactly one GPU1 q4_1 try_drw2s2 site")
        m = q4_1_matches[0]
        cond = m.group(1)
        for k in (2, 3, 4):
            self.assertIn(f"kept_cur == {k}", cond)
            self.assertIn(f"S[size_t(cur)].wlen == {k}", cond)
            self.assertIn(f"!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > {k}", cond)

        dispatch = _extract_block(self.seams[m.end() :], "if (try_drw2s2) {")
        self.assertIn("sym_pp_draft_rows1_2step_dev_embed_argmax(", dispatch)
        self.assertIn("sym_pp_draft_rows2_2step_dev_embed_argmax(", dispatch)
        self.assertIn("sym_pp_draft_rows3_2step_dev_embed_argmax(", dispatch)
        self.assertIn("S[size_t(cur)].toks[3], sl_cur.next", dispatch)
        self.assertIn("e1->ahead_pos_ = e1->pos_;", dispatch)

    def test_drft2_telemetry_not_misattributed_to_fallback(self) -> None:
        m_drft2_call = self.seams.find("sym_pp_draft_2step_dev_embed_argmax(")
        self.assertGreater(m_drft2_call, 0)
        # Locate the call site inside try_drw2s2 fallback block.
        call_site = self.seams.find("return sym_pp_draft_2step_dev_embed_argmax(")
        self.assertGreater(call_site, 0)
        ok_branch = _extract_block(self.seams[call_site:], "if (fused_2step_ok) {")
        self.assertIn("prof.record_draft(bp::Draft::drft2);", ok_branch)
        self.assertNotIn("bp::Draft::fallback", ok_branch)

    def test_bgen_profile_backward_compatible_drft2_enum(self) -> None:
        self.assertIn("enum class Draft { drwb, drbt, drw2, fallback, drft2 };", self.prof)
        self.assertIn("std::array<unsigned long long, 5> drafts{};", self.prof)
        self.assertIn('if (s.drafts[4] > 0)', self.prof)
        self.assertIn('" drft2=%llu"', self.prof)


if __name__ == "__main__":
    unittest.main()
