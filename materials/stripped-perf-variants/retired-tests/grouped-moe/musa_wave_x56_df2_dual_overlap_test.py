#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
O-24 L4 (DF2 dual-slot Tik-Tok draft/stage0 overlap decoupling) &
fb_dr=126 / dr0_dst+1==kDr1Dst native multi-step reachability.

Coverage:
  R1_L4_DF2_DUAL_OVERLAP_CONTRACT : Verify musa_sym_pp_bgen_df2_tiktok no longer
                                    unconditionally blocks on df2_finish_guess(cur, true)
                                    right before launching sym_pp_window_stage0(&e0, cur.toks, ...)
                                    in the same turn, while preserving loop-exit
                                    draft_finish cleanup.
  R2_DF2_SEQ_SLOT_AND_POISON      : Verify musa_df2_slot_for_seq keeps seq-based
                                    ownership (never idx==0 / s_i binding),
                                    S[0].df2_slot != S[1].df2_slot guard stays intact,
                                    and df2_owner_poison checks/resets stay intact.
  R3_FB_DR_126_AND_KDR1_DST       : Verify hybrid fused multi-step success
                                    (fused_steps_ok > 0) does NOT unconditionally
                                    call prof.record_draft(bp::Draft::fallback), and
                                    that under HERD_MUSA_B2_HYBRID_MAX_WLEN=4,
                                    dr0_dst + 1 == kDr1Dst is reachable (not 5 == 4).
  R4_ADVERSARIAL_MUTANTS_KILLED   : 7 single-fault mutants proving R1/R2/R3 catch
                                    every regression.
"""

from __future__ import annotations

import pathlib
import re
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*[\s\S]*?\*/", "", src)
    return re.sub(r"//[^\n]*", "", src)


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function(clean_src: str, fn_name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    pos = 0
    best: Optional[str] = None
    while True:
        m = pat.search(clean_src, pos)
        if not m:
            return best
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            return best
        tail = clean_src[rp + 1 : rp + 80]
        m_brace = re.match(r"\s*(?:const\s*)?(?:noexcept\s*)?\{", tail)
        if not m_brace:
            pos = rp + 1
            continue
        lb = rp + 1 + m_brace.end() - 1
        rb = find_matching(clean_src, lb, "{", "}")
        if rb < 0:
            return best
        ls = clean_src.rfind("\n", 0, m.start()) + 1
        cand = clean_src[ls : rb + 1]
        if best is None or len(cand) > len(best):
            best = cand
        pos = rb + 1


def audit_r1_l4_df2_dual_overlap(tiktok_fn: Optional[str]) -> List[str]:
    """R1: O-24 L4 — decouple df2_finish_guess(cur, true) from stage0(cur)."""
    if not tiktok_fn:
        return ["E_L4_TIKTOK_FN_MISSING"]
    errs: List[str] = []

    m_loop = re.search(r"for\s*\(\s*int\s+beat\s*=\s*0\s*;", tiktok_fn)
    if not m_loop:
        return ["E_L4_BEAT_LOOP_MISSING"]
    loop_brace = tiktok_fn.find("{", m_loop.end())
    loop_end = find_matching(tiktok_fn, loop_brace, "{", "}")
    if loop_brace < 0 or loop_end < 0:
        return ["E_L4_BEAT_LOOP_UNBALANCED"]
    loop_body = tiktok_fn[loop_brace : loop_end + 1]
    after_loop = tiktok_fn[loop_end + 1 :]

    # Must NOT unconditionally finish cur's draft right before launching stage0(cur)
    # in the same turn.
    if re.search(
        r"if\s*\(\s*launched\s*\)\s*\{\s*df2_finish_guess\s*\(\s*cur\s*,\s*true\s*\)\s*;\s*\}\s*if\s*\(\s*more_beats\s*\)",
        loop_body,
    ):
        errs.append("E_L4_BLOCKING_FINISH_BEFORE_STAGE0")

    # Stronger ordering check: within the same-turn tail starting at draft_launch,
    # stage0(cur) must not sit strictly behind a synchronous df2_finish_guess(cur, true).
    m_stage0_tail = re.search(
        r"if\s*\(\s*more_beats\s*\)\s*\{[\s\S]*?sym_pp_window_stage0\s*\(\s*&e0\s*,\s*cur\.toks",
        loop_body,
    )
    if not m_stage0_tail:
        errs.append("E_L4_STAGE0_CUR_MISSING")
    else:
        pre_stage0 = loop_body[max(0, m_stage0_tail.start() - 260) : m_stage0_tail.start()]
        if "df2_finish_guess(cur, true)" in pre_stage0:
            errs.append("E_L4_FINISH_CUR_BLOCKS_STAGE0_CUR")

    # Cleanup of any still-inflight draft on loop exit must be preserved.
    if not re.search(
        r"for\s*\(\s*Df2TikSlot&\s+slot\s*:\s*S\s*\)\s*df2_finish_guess\s*\(\s*slot\s*,\s*false\s*\)\s*;",
        after_loop,
    ):
        errs.append("E_L4_EXIT_FINISH_CLEANUP_MISSING")

    return errs


def audit_r2_seq_slot_and_poison(
    slot_fn: Optional[str],
    tiktok_fn: Optional[str],
    reset_fn: Optional[str],
) -> List[str]:
    """R2: seq-based DF2 slot ownership, slot uniqueness, and poison cleanup."""
    errs: List[str] = []

    if not slot_fn:
        errs.append("E_R2_SLOT_FOR_SEQ_MISSING")
    else:
        if "st->df2_seq_owner[slot] == seq" not in slot_fn:
            errs.append("E_R2_SEQ_OWNER_LOOKUP_MISSING")
        if "st->df2_seq_owner[slot] < 0" not in slot_fn:
            errs.append("E_R2_SEQ_OWNER_ALLOC_MISSING")
        if "if (slot == 0) st->prompt_seq0 = seq;" not in slot_fn:
            errs.append("E_R2_PROMPT_SEQ0_BIND_MISSING")

    if not tiktok_fn:
        errs.append("E_R2_TIKTOK_FN_MISSING")
    else:
        if "musa_df2_slot_for_seq(df2_st, st_slot.seq, true)" not in tiktok_fn:
            errs.append("E_R2_TIKTOK_NOT_USING_SEQ_BINDING")
        if re.search(r"st_slot\.df2_slot\s*=\s*(?:s_i|idx|0|1)\b", tiktok_fn):
            errs.append("E_R2_TIKTOK_HARDCODED_IDX_SLOT")
        if "if (df2_st->df2_owner_poison[st_slot.df2_slot]) return false;" not in tiktok_fn:
            errs.append("E_R2_TIKTOK_POISON_CHECK_MISSING")
        if "if (S[0].df2_slot == S[1].df2_slot) return false;" not in tiktok_fn:
            errs.append("E_R2_TIKTOK_SLOT_COLLISION_GUARD_MISSING")

    if not reset_fn:
        errs.append("E_R2_ON_RESET_MISSING")
    else:
        if "st->df2_owner_poison[slot] = false;" not in reset_fn:
            errs.append("E_R2_RESET_DUAL_POISON_CLEAR_MISSING")
        if "st->df2_seq_owner[slot] = -1;" not in reset_fn:
            errs.append("E_R2_RESET_DUAL_OWNER_CLEAR_MISSING")
        if "st->df2_owner_poison[0] = false;" not in reset_fn or "st->df2_owner_poison[1] = false;" not in reset_fn:
            errs.append("E_R2_RESET_SOLO_POISON_CLEAR_MISSING")

    return errs


def audit_r3_fb_dr_126_and_kdr1_dst(clean_src: str) -> List[str]:
    """R3: fb_dr=126 fallback misattribution & dr0_dst+1 == kDr1Dst reachability."""
    errs: List[str] = []

    # 1. Hybrid fused_steps_ok > 0 branch must NOT unconditionally record bp::Draft::fallback.
    m_hyb_ok = re.search(r"if\s*\(\s*fused_steps_ok\s*>\s*0\s*\)\s*\{", clean_src)
    if not m_hyb_ok:
        errs.append("E_R3_FUSED_STEPS_OK_BRANCH_MISSING")
    else:
        lb = m_hyb_ok.end() - 1
        rb = find_matching(clean_src, lb, "{", "}")
        body = clean_src[lb : rb + 1] if rb > lb else ""
        if "prof.record_draft(bp::Draft::fallback)" in body:
            errs.append("E_R3_HYBRID_SUCCESS_RECORDS_FALLBACK")

    # 2. dr0_dst and kDr1Dst must not collide (dr0_dst=4 with hardcoded kDr1Dst=4 makes 5==4 always false).
    m_dr0 = re.search(r"const\s+int\s+dr0_dst\s*=([^;]+);", clean_src)
    m_dr1 = re.search(r"(?:constexpr\s+)?(?:const\s+)?int\s+kDr1Dst\s*=([^;]+);", clean_src)
    if not m_dr0 or not m_dr1:
        errs.append("E_R3_DR_DST_DEFS_MISSING")
    else:
        dr0_expr = m_dr0.group(1)
        dr1_expr = m_dr1.group(1).strip()
        if dr1_expr == "4" and "b2_hybrid_max_wlen" in dr0_expr:
            errs.append("E_R3_KDR1_DST_HARDCODED_4_WITH_HYBRID_WLEN")

    return errs


# Minimal synthetic GREEN baselines used exclusively to prove R4 mutants are killed.
SYNTH_GREEN_TIKTOK = r"""
bool musa_sym_pp_bgen_df2_tiktok() {
    for (Df2TikSlot& st_slot : S) {
        st_slot.df2_slot = musa_df2_slot_for_seq(df2_st, st_slot.seq, true);
        if (st_slot.df2_slot < 0) return false;
        if (df2_st->df2_owner_poison[st_slot.df2_slot]) return false;
    }
    if (S[0].df2_slot == S[1].df2_slot) return false;
    for (int beat = 0; beat < max_beats; ++beat) {
        for (int turn = 0; turn < 2; ++turn) {
            if (more_beats) {
                cudaSetDevice(0);
                e0.hold(cur.seq);
                sym_pp_window_stage0(&e0, cur.toks, cur.wlen, nullptr, mb_cur, mb_nxt, cur.snap0, cur.snap_key);
                pending_stage0[turn] = true;
                std::swap(mb_cur, mb_nxt);
            }
        }
    }
    for (Df2TikSlot& slot : S) df2_finish_guess(slot, false);
    return true;
}
"""

SYNTH_GREEN_R3 = r"""
const int dr0_dst = b2_wlen3_ready ? 3 : (b2_hybrid_ready ? b2_hybrid_max_wlen : (b2_suffix_mtp_ready ? (2 + b2_suffix_max_extra) : 2));
const int kDr1Dst = dr0_dst + 1;
if (fused_steps_ok > 0) {
    if (fused_steps_ok == 1) prof.record_draft(bp::Draft::drft1);
    e1->ahead_pos_ = e1->pos_;
    e1->ahead_tok_ = sl_cur.next;
}
"""


class TestWaveX56Df2DualOverlap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clean_src = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        cls.slot_fn = extract_function(cls.clean_src, "musa_df2_slot_for_seq")
        cls.tiktok_fn = extract_function(cls.clean_src, "musa_sym_pp_bgen_df2_tiktok")
        cls.reset_fn = extract_function(cls.clean_src, "musa_q4_on_reset")

    def test_r1_l4_df2_dual_overlap_contract(self) -> None:
        self.assertEqual(audit_r1_l4_df2_dual_overlap(self.tiktok_fn), [])

    def test_r2_df2_seq_slot_and_poison_contract(self) -> None:
        self.assertEqual(
            audit_r2_seq_slot_and_poison(self.slot_fn, self.tiktok_fn, self.reset_fn),
            [],
        )

    def test_r3_fb_dr_126_and_kdr1_dst_contract(self) -> None:
        self.assertEqual(audit_r3_fb_dr_126_and_kdr1_dst(self.clean_src), [])

    def test_r4_adversarial_mutants_killed(self) -> None:
        # Sanity: synthetic baselines and real R2 pass before mutation.
        self.assertEqual(audit_r1_l4_df2_dual_overlap(SYNTH_GREEN_TIKTOK), [])
        self.assertEqual(
            audit_r2_seq_slot_and_poison(self.slot_fn, self.tiktok_fn, self.reset_fn),
            [],
        )
        self.assertEqual(audit_r3_fb_dr_126_and_kdr1_dst(SYNTH_GREEN_R3), [])

        mutants: Sequence[Tuple[str, bool]] = (
            (
                "M01_L4_REBLOCK_FINISH_BEFORE_STAGE0",
                bool(
                    audit_r1_l4_df2_dual_overlap(
                        SYNTH_GREEN_TIKTOK.replace(
                            "if (more_beats) {",
                            "if (launched) { df2_finish_guess(cur, true); }\n            if (more_beats) {",
                            1,
                        )
                    )
                ),
            ),
            (
                "M02_L4_DROP_EXIT_FINISH_CLEANUP",
                bool(
                    audit_r1_l4_df2_dual_overlap(
                        SYNTH_GREEN_TIKTOK.replace(
                            "for (Df2TikSlot& slot : S) df2_finish_guess(slot, false);",
                            "",
                            1,
                        )
                    )
                ),
            ),
            (
                "M03_SLOT_REVERT_IDX_ZERO",
                bool(
                    audit_r2_seq_slot_and_poison(
                        self.slot_fn,
                        (self.tiktok_fn or "").replace(
                            "musa_df2_slot_for_seq(df2_st, st_slot.seq, true)",
                            "s_i",
                            1,
                        ),
                        self.reset_fn,
                    )
                ),
            ),
            (
                "M04_DROP_SLOT_COLLISION_GUARD",
                bool(
                    audit_r2_seq_slot_and_poison(
                        self.slot_fn,
                        (self.tiktok_fn or "").replace(
                            "if (S[0].df2_slot == S[1].df2_slot) return false;",
                            "",
                            1,
                        ),
                        self.reset_fn,
                    )
                ),
            ),
            (
                "M05_DROP_POISON_RESET",
                bool(
                    audit_r2_seq_slot_and_poison(
                        self.slot_fn,
                        self.tiktok_fn,
                        (self.reset_fn or "").replace(
                            "st->df2_owner_poison[slot] = false;",
                            "",
                            1,
                        ),
                    )
                ),
            ),
            (
                "M06_FB_DR_UNCONDITIONAL_FALLBACK",
                bool(
                    audit_r3_fb_dr_126_and_kdr1_dst(
                        SYNTH_GREEN_R3.replace(
                            "if (fused_steps_ok == 1) prof.record_draft(bp::Draft::drft1);",
                            "prof.record_draft(bp::Draft::fallback);",
                            1,
                        )
                    )
                ),
            ),
            (
                "M07_DR0_KDR1_COLLISION_5_EQ_4",
                bool(
                    audit_r3_fb_dr_126_and_kdr1_dst(
                        SYNTH_GREEN_R3.replace(
                            "const int kDr1Dst = dr0_dst + 1;",
                            "constexpr int kDr1Dst = 4;",
                            1,
                        )
                    )
                ),
            ),
        )
        for mid, killed in mutants:
            self.assertTrue(killed, f"Mutant {mid} escaped!")


if __name__ == "__main__":
    unittest.main()
