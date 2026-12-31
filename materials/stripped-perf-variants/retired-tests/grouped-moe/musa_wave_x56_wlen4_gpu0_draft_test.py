#!/usr/bin/env python3
"""Wave 16 Independent Adversarial QA Suite (RED Contract):
O-24/Wave16 wlen=4 (3-step MTP draft) in GPU0 draft branch.

Coverage:
  R1_GPU0_DRAFT_WLEN4_GATE     : seams.cpp:19360-19415 use_gpu0_draft allows
                                 wlen=4 / 3-step mode and verifies
                                 q4_dr0->wlogits_rows_ has capacity for 3-step
                                 pick slots (dr0_dst + 2 / kDr2Dst).
  R2_GPU0_DRAFT_WLEN4_BODY     : seams.cpp:20124-20265 GPU0 draft branch handles
                                 want_wlen4_cur, dispatches
                                 sym_pp_draft_rows1_3step_dev_embed_argmax
                                 (kept_cur == 2) and
                                 sym_pp_draft_3step_dev_embed_argmax (fallback /
                                 all other cases), preserves ahead_pos_
                                 invariants (NEVER step1/step2 positions), and
                                 writes S[size_t(cur)].toks[0..3] with
                                 wlen in {1,2,3,4}.
  R3_ADVERSARIAL_MUTANTS       : Positive control + single-fault mutants proving
                                 R1 and R2 catch regressions accurately.
"""

from __future__ import annotations

import pathlib
import re
import unittest
from typing import List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*[\s\S]*?\*/", "", src)
    return re.sub(r"//[^\n]*", "", src)


def extract_gpu0_draft_branch(clean: str) -> str:
    """Extract GPU0 draft branch between keep_gpu0(cur, kept_cur) and else if (N == 2)."""
    m = re.search(
        r"keep_gpu0\(cur,\s*kept_cur\);([\s\S]*?)\}\s*else\s*if\s*\(\s*N\s*==\s*2\s*\)",
        clean,
    )
    return m.group(1) if m else ""


def check_r1_gpu0_draft_wlen4_gate(src: str) -> List[str]:
    """Verify GPU0 draft gate permits wlen=4 and validates wlogits_rows_ for 3-step slots."""
    clean = strip_comments(src)
    errs: List[str] = []

    m_q4 = re.search(
        r"Qwen4\s*\*\s*q4_dr0\s*=\s*\(([^;]+?)\)\s*\?\s*musa_gpu0_draft_lookup",
        clean,
        re.DOTALL,
    )
    if not m_q4:
        errs.append("q4_dr0 gate declaration not found")
        return errs
    gate_expr = re.sub(r"\s+", " ", m_q4.group(1))
    for forbidden in ("!b2_wlen3_ready", "!b2_wlen4_ready", "!b2_hybrid_ready"):
        if forbidden in gate_expr:
            errs.append(f"q4_dr0 gate blocks wlen3/4 via {forbidden}: {gate_expr}")

    m_use = re.search(
        r"bool\s+use_gpu0_draft\s*=\s*\(([^;]+?)\)\s*;",
        clean,
        re.DOTALL,
    )
    if not m_use:
        errs.append("use_gpu0_draft declaration not found")
        return errs
    use_expr = re.sub(r"\s+", " ", m_use.group(1))

    has_wlen4_slot_cap = bool(
        re.search(
            r"q4_dr0->wlogits_rows_\s*>\s*(?:kDr2Dst|dr0_dst\s*\+\s*2|kDr1Dst\s*\+\s*1)"
            r"|q4_dr0->wlogits_rows_\s*>=\s*(?:dr0_dst\s*\+\s*3|kDr1Dst\s*\+\s*2|kDr2Dst\s*\+\s*1)",
            use_expr,
        )
    )
    if not has_wlen4_slot_cap:
        errs.append(
            "use_gpu0_draft missing 3-step wlogits_rows_ capacity check "
            f"(expected > kDr2Dst / > dr0_dst + 2 / >= dr0_dst + 3): {use_expr}"
        )

    has_wlen4_cond = bool(
        re.search(
            r"b2_wlen4_ready|b2_hybrid_max_wlen|musa_b2_hybrid_max_wlen|b2_mtp_steps|musa_b2_mtp_steps",
            use_expr,
        )
    )
    if not has_wlen4_cond:
        errs.append(
            "use_gpu0_draft does not gate 3-step slot capacity on wlen=4 / hybrid / mtp_steps: "
            f"{use_expr}"
        )
    return errs


def check_r2_gpu0_draft_wlen4_body(src: str) -> List[str]:
    """Verify GPU0 draft branch supports want_wlen4_cur, 3-step primitives, ahead_pos_, toks[0..3], wlen=4."""
    clean = strip_comments(src)
    errs: List[str] = []
    body = extract_gpu0_draft_branch(clean)
    if not body:
        return ["GPU0 draft branch body not found"]

    if not re.search(r"\bif\s*\([^)]*\bwant_wlen4_cur\b[^)]*\)", body):
        errs.append("GPU0 draft branch missing want_wlen4_cur condition")

    for fn in (
        "sym_pp_draft_rows1_3step_dev_embed_argmax",
        "sym_pp_draft_3step_dev_embed_argmax",
    ):
        if fn not in body:
            errs.append(f"GPU0 draft branch missing 3-step primitive: {fn}")

    # kept_cur == 2 must guard rows1_3step dispatch.
    if not re.search(
        r"kept_cur\s*==\s*2[\s\S]{0,400}sym_pp_draft_rows1_3step_dev_embed_argmax",
        body,
    ):
        errs.append(
            "GPU0 draft branch missing kept_cur == 2 guard before sym_pp_draft_rows1_3step_dev_embed_argmax"
        )

    # ahead_pos_ invariants: ONLY step0 commits exact hn_; never step1/step2!
    if not re.search(r"q4_dr0->ahead_pos_\s*=\s*pos_old\s*\+\s*2", body):
        errs.append("GPU0 draft branch missing q4_dr0->ahead_pos_ = pos_old + 2 for kept_cur == 2")
    if not re.search(r"q4_dr0->ahead_pos_\s*=\s*q4_dr0->pos_\s*;", body):
        errs.append("GPU0 draft branch missing q4_dr0->ahead_pos_ = q4_dr0->pos_ for 3-step fallback")
    for bad_pat, label in (
        (r"q4_dr0->ahead_pos_\s*=\s*pos_old\s*\+\s*[34]", "pos_old + 3/4"),
        (r"q4_dr0->ahead_pos_\s*=\s*q4_dr0->pos_\s*\+\s*[12]", "q4_dr0->pos_ + 1/2"),
    ):
        if re.search(bad_pat, body):
            errs.append(f"GPU0 draft branch violates ahead_pos_ invariant: sets {label}")

    # Must write toks[0..3] and allow wlen = 4.
    for idx in (0, 1, 2, 3):
        if not re.search(rf"S\[size_t\(cur\)\]\.toks\[{idx}\]\s*=", body):
            errs.append(f"GPU0 draft branch missing S[size_t(cur)].toks[{idx}] assignment")
    if not re.search(r"S\[size_t\(cur\)\]\.wlen\s*=[^;]*\b4\b", body):
        errs.append("GPU0 draft branch does not support wlen = 4")
    return errs


GOOD_SYNTHETIC_SNIPPET = r"""
Qwen4* q4_dr0 = (N == 2 && !b2_split_draft_env && !b2_suffix_mtp_ready && q4_1)
                    ? musa_gpu0_draft_lookup(&e0) : nullptr;
bool use_gpu0_draft = (q4_dr0 != nullptr && q4_dr0->wlogits_rows_ > dr0_dst &&
                       (!b2_wlen3_ready || (dr0_dst + 1 == kDr1Dst && q4_dr0->wlogits_rows_ > kDr1Dst)) &&
                       (!b2_wlen4_ready || (dr0_dst + 2 == kDr2Dst && q4_dr0->wlogits_rows_ > kDr2Dst)));
keep_gpu0(cur, kept_cur);
const bool want_wlen4_cur = b2_wlen4_ready && want_next_cur;
if (want_wlen4_cur) {
    if (kept_cur == 2) {
        drw2_ok = sym_pp_draft_rows1_3step_dev_embed_argmax(q4_dr0, 0, 0, nullptr, nullptr, dr0_dst, mb_cur);
        q4_dr0->ahead_pos_ = pos_old + 2;
    }
    if (!drw2_ok) {
        drw2_ok = sym_pp_draft_3step_dev_embed_argmax(q4_dr0, 0, nullptr, nullptr, dr0_dst, mb_cur);
        q4_dr0->ahead_pos_ = q4_dr0->pos_;
    }
}
S[size_t(cur)].toks[0] = sl_cur.next;
S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;
S[size_t(cur)].toks[3] = (g_next >= 0 && g_next2 >= 0 && g_next3 >= 0) ? g_next3 : 0;
S[size_t(cur)].wlen = (g_next >= 0) ? ((g_next2 >= 0) ? ((g_next3 >= 0) ? 4 : 3) : 2) : 1;
} else if (N == 2) {
"""


class Wave16Wlen4Gpu0DraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_gpu0_draft_wlen4_gate(self) -> None:
        errs = check_r1_gpu0_draft_wlen4_gate(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r2_gpu0_draft_wlen4_body(self) -> None:
        errs = check_r2_gpu0_draft_wlen4_body(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r3_adversarial_mutants(self) -> None:
        # Positive control must pass both R1 and R2.
        self.assertEqual(check_r1_gpu0_draft_wlen4_gate(GOOD_SYNTHETIC_SNIPPET), [])
        self.assertEqual(check_r2_gpu0_draft_wlen4_body(GOOD_SYNTHETIC_SNIPPET), [])

        mutants: List[Tuple[str, str, str, str]] = [
            ("M1_block_wlen4_in_q4_gate", "r1", "!b2_split_draft_env", "!b2_wlen4_ready && !b2_split_draft_env"),
            ("M2_drop_kdr2dst_cap_check", "r1", "q4_dr0->wlogits_rows_ > kDr2Dst", "q4_dr0->wlogits_rows_ > kDr1Dst"),
            ("M3_drop_wlen4_gate_cond", "r1", "!b2_wlen4_ready || ", ""),
            ("M4_drop_want_wlen4_cur", "r2", "if (want_wlen4_cur)", "if (want_wlen3_cur)"),
            ("M5_drop_rows1_3step", "r2", "sym_pp_draft_rows1_3step_dev_embed_argmax", "sym_pp_draft_rows1_2step_dev_embed_argmax"),
            ("M6_drop_3step_fallback", "r2", "sym_pp_draft_3step_dev_embed_argmax", "sym_pp_draft_2step_dev_embed_argmax"),
            ("M7_ahead_pos_plus3", "r2", "q4_dr0->ahead_pos_ = pos_old + 2;", "q4_dr0->ahead_pos_ = pos_old + 3;"),
            ("M8_ahead_pos_pos_plus1", "r2", "q4_dr0->ahead_pos_ = q4_dr0->pos_;", "q4_dr0->ahead_pos_ = q4_dr0->pos_ + 1;"),
            ("M9_drop_toks3", "r2", "S[size_t(cur)].toks[3] =", "// dropped"),
            ("M10_cap_wlen_at_3", "r2", "? 4 : 3", "? 3 : 3"),
        ]
        checkers = {
            "r1": check_r1_gpu0_draft_wlen4_gate,
            "r2": check_r2_gpu0_draft_wlen4_body,
        }
        for name, target, old, new in mutants:
            mutated = GOOD_SYNTHETIC_SNIPPET.replace(old, new, 1)
            self.assertNotEqual(mutated, GOOD_SYNTHETIC_SNIPPET, f"mutant {name} failed to apply")
            errs = checkers[target](mutated)
            self.assertTrue(len(errs) > 0, f"mutant {name} was NOT caught by {target}")


if __name__ == "__main__":
    unittest.main()
