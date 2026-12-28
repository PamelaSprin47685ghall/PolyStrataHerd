#!/usr/bin/env python3
"""Wave 14 Independent Adversarial QA Suite (RED Contract):
wlen=3 + GPU0_DRAFT, tot_rows==2 profiling gate, and layerdump can_down_combine guard.

Coverage:
  R1_GPU0_DRAFT_WLEN3_GATE     : seams.cpp:19369-19375 no longer hardcodes
                                 !b2_wlen3_ready blocking GPU0 draft; when
                                 b2_wlen3_ready is true, checks
                                 dr0_dst + 1 == kDr1Dst and
                                 q4_dr0->wlogits_rows_ > kDr1Dst.
  R2_GPU0_DRAFT_WLEN3_BODY     : seams.cpp GPU0 draft branch supports
                                 want_wlen3_cur, dispatching
                                 sym_pp_draft_rows1_2step_dev_embed_argmax
                                 (kept_cur==2),
                                 sym_pp_draft_rows2_2step_dev_embed_argmax
                                 (kept_cur==3), and
                                 sym_pp_draft_2step_dev_embed_argmax (fallback),
                                 preserving ahead_pos_ invariants and writing
                                 toks[0..2] with wlen in {1,2,3}.
  R3_PROF_STAGE_TOT_ROWS_2     : seams.cpp:17091 allows tot_rows == 2 (alongside
                                 4/8/16) in do_prof_p0.
  R4_DOWN_COMBINE_LAYERDUMP    : seams.cpp:3460-3466 can_down_combine includes
                                 HERD_MUSA_LAYER_DUMP_POS static env guard.
  R5_ADVERSARIAL_MUTANTS       : Synthetic single-fault mutants proving R1-R4
                                 catch regressions accurately.

Note on skipped R5 (imma_u4_experts.hip:13702 down_r64 R==3):
  Skipped intentionally. Both imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel
  (line 13335) and imma_launch_moe_dedup_down_r64 (line 13585) enforce
  static_assert(R == 2 || R == 4 || R == 8); unlocking only line 13702 fails to
  compile, and HERD_MUSA_MOE_DEDUP_DOWN_R64 is default OFF after 2x MTT S80 A/B
  measured -0.79%..-2.08% regression across all 8 cases.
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


def check_r1_gpu0_draft_gate(src: str) -> List[str]:
    """Verify seams.cpp GPU0 draft gate enables b2_wlen3_ready with kDr1Dst bounds check."""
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
    if "!b2_wlen3_ready" in gate_expr:
        errs.append(f"q4_dr0 gate still hardcodes !b2_wlen3_ready: {gate_expr}")

    m_use = re.search(
        r"bool\s+use_gpu0_draft\s*=\s*\(([^;]+?)\)\s*;",
        clean,
        re.DOTALL,
    )
    if not m_use:
        errs.append("use_gpu0_draft declaration not found")
        return errs
    use_expr = re.sub(r"\s+", " ", m_use.group(1))
    if "wlogits_rows_ > kDr1Dst" not in use_expr and "wlogits_rows_>kDr1Dst" not in use_expr:
        errs.append(f"use_gpu0_draft missing wlogits_rows_ > kDr1Dst check for wlen3: {use_expr}")
    if "b2_wlen3_ready" not in use_expr:
        errs.append(f"use_gpu0_draft does not condition kDr1Dst check on b2_wlen3_ready: {use_expr}")
    if "dr0_dst + 1 == kDr1Dst" not in use_expr and "dr0_dst+1==kDr1Dst" not in use_expr:
        errs.append(f"use_gpu0_draft missing dr0_dst + 1 == kDr1Dst invariant: {use_expr}")
    return errs


def extract_gpu0_draft_branch(clean: str) -> str:
    """Extract the GPU0 draft branch from seams.cpp (between keep_gpu0(cur, kept_cur) and else if (N == 2))."""
    m = re.search(
        r"keep_gpu0\(cur,\s*kept_cur\);([\s\S]*?)\}\s*else\s*if\s*\(\s*N\s*==\s*2\s*\)",
        clean,
    )
    return m.group(1) if m else ""


def check_r2_gpu0_draft_wlen3_body(src: str) -> List[str]:
    """Verify GPU0 draft branch supports want_wlen3_cur with 2-step primitives, ahead_pos_, and toks[0..2]."""
    clean = strip_comments(src)
    errs: List[str] = []
    body = extract_gpu0_draft_branch(clean)
    if not body:
        return ["GPU0 draft branch body not found"]

    if "want_wlen3_cur" not in body:
        errs.append("GPU0 draft branch missing want_wlen3_cur condition")

    for fn in (
        "sym_pp_draft_rows1_2step_dev_embed_argmax",
        "sym_pp_draft_rows2_2step_dev_embed_argmax",
        "sym_pp_draft_2step_dev_embed_argmax",
    ):
        if fn not in body:
            errs.append(f"GPU0 draft branch missing 2-step primitive: {fn}")

    # Check kept_cur == 2 and kept_cur == 3 dispatch presence
    if not re.search(r"kept_cur\s*==\s*3", body):
        errs.append("GPU0 draft branch missing kept_cur == 3 dispatch for rows2 2-step")

    # Check ahead_pos_ invariants
    if not re.search(r"q4_dr0->ahead_pos_\s*=\s*pos_old\s*\+\s*2", body):
        errs.append("GPU0 draft branch missing q4_dr0->ahead_pos_ = pos_old + 2 for kept_cur == 2")
    if re.search(r"q4_dr0->ahead_pos_\s*=\s*pos_old\s*\+\s*3", body):
        errs.append("GPU0 draft branch violates invariant: sets q4_dr0->ahead_pos_ = pos_old + 3")
    if not re.search(r"q4_dr0->ahead_pos_\s*=\s*q4_dr0->pos_", body):
        errs.append("GPU0 draft branch missing q4_dr0->ahead_pos_ = q4_dr0->pos_ for kept_cur==3/DRFT2")
    if re.search(r"q4_dr0->ahead_pos_\s*=\s*q4_dr0->pos_\s*\+\s*1", body):
        errs.append("GPU0 draft branch violates invariant: sets q4_dr0->ahead_pos_ = q4_dr0->pos_ + 1")

    # Check toks[0..2] and wlen 3
    if not re.search(r"S\[size_t\(cur\)\]\.toks\[2\]\s*=", body):
        errs.append("GPU0 draft branch missing S[size_t(cur)].toks[2] assignment")
    if not re.search(r"wlen\s*=.*3", body):
        errs.append("GPU0 draft branch does not support wlen = 3")
    return errs


def check_r3_prof_stage_tot_rows_2(src: str) -> List[str]:
    """Verify do_prof_p0 allows tot_rows == 2 alongside 4, 8, 16."""
    clean = strip_comments(src)
    m = re.search(r"const\s+bool\s+do_prof_p0\s*=\s*([^;]+);", clean, re.DOTALL)
    if not m:
        return ["do_prof_p0 declaration not found"]
    expr = re.sub(r"\s+", " ", m.group(1))
    errs: List[str] = []
    for r in (2, 4, 8, 16):
        if not re.search(rf"tot_rows\s*==\s*{r}\b", expr):
            errs.append(f"do_prof_p0 missing tot_rows == {r}: {expr}")
    return errs


def check_r4_down_combine_layerdump_guard(src: str) -> List[str]:
    """Verify can_down_combine guards against HERD_MUSA_LAYER_DUMP_POS."""
    clean = strip_comments(src)
    m = re.search(
        r"const\s+bool\s+can_down_combine\s*=([\s\S]*?q4_dc->gr_inj_ffn_\s*;)",
        clean,
    )
    if not m:
        m = re.search(r"const\s+bool\s+can_down_combine\s*=([\s\S]*?q4_dc->r_\s*;)", clean)
    if not m:
        return ["can_down_combine declaration not found"]
    expr = re.sub(r"\s+", " ", m.group(1))
    has_env_guard = bool(
        re.search(
            r'std::getenv\(\s*"HERD_MUSA_LAYER_DUMP_POS"\s*\)[\s\S]*?return\s+!on\s*;',
            expr,
        )
    )
    if not has_env_guard:
        return [f"can_down_combine missing HERD_MUSA_LAYER_DUMP_POS static env guard: {expr}"]
    return []


# Reference compliant snippet used exclusively to validate mutant killers in R5.
GOOD_SYNTHETIC_SNIPPET = r"""
const bool can_down_combine = !split_parity_active && !e->opt_.dump && []() noexcept { static const bool on = []() noexcept { const char* p = std::getenv("HERD_MUSA_LAYER_DUMP_POS"); return p && p[0] != 0; }(); return !on; }() && q4_dc->r_;
const bool do_prof_p0 = prof_packed0 && (tot_rows == 2 || tot_rows == 4 || tot_rows == 8 || tot_rows == 16) && prof_p0_cnt[tot_rows].fetch_add(1) == 4;
Qwen4* q4_dr0 = (N == 2 && !b2_split_draft_env && !b2_suffix_mtp_ready && q4_1) ? musa_gpu0_draft_lookup(&e0) : nullptr;
bool use_gpu0_draft = (q4_dr0 != nullptr && q4_dr0->wlogits_rows_ > dr0_dst && (!b2_wlen3_ready || (dr0_dst + 1 == kDr1Dst && q4_dr0->wlogits_rows_ > kDr1Dst)));
keep_gpu0(cur, kept_cur);
const bool want_wlen3_cur = b2_wlen3_ready && want_next_cur;
if (want_wlen3_cur) {
    if (kept_cur == 2) {
        drw2_ok = sym_pp_draft_rows1_2step_dev_embed_argmax(q4_dr0, 0, 0, nullptr, nullptr, dr0_dst, mb_cur);
        q4_dr0->ahead_pos_ = pos_old + 2;
    } else if (kept_cur == 3) {
        drw2_ok = sym_pp_draft_rows2_2step_dev_embed_argmax(q4_dr0, 0, 0, 0, nullptr, nullptr, dr0_dst, mb_cur);
        q4_dr0->ahead_pos_ = q4_dr0->pos_;
    }
    if (!drw2_ok) {
        drw2_ok = sym_pp_draft_2step_dev_embed_argmax(q4_dr0, 0, nullptr, nullptr, dr0_dst, mb_cur);
        q4_dr0->ahead_pos_ = q4_dr0->pos_;
    }
}
S[size_t(cur)].toks[0] = sl_cur.next;
S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;
S[size_t(cur)].wlen = (g_next >= 0) ? ((g_next2 >= 0) ? 3 : 2) : 1;
} else if (N == 2) {
"""


class Wave14Wlen3Gpu0DraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_gpu0_draft_wlen3_gate(self) -> None:
        errs = check_r1_gpu0_draft_gate(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r2_gpu0_draft_wlen3_body(self) -> None:
        errs = check_r2_gpu0_draft_wlen3_body(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r3_prof_stage_tot_rows_2(self) -> None:
        errs = check_r3_prof_stage_tot_rows_2(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r4_down_combine_layerdump_guard(self) -> None:
        errs = check_r4_down_combine_layerdump_guard(self.seams_src)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r5_adversarial_mutants(self) -> None:
        # Baseline good snippet must pass all 4 checkers.
        self.assertEqual(check_r1_gpu0_draft_gate(GOOD_SYNTHETIC_SNIPPET), [])
        self.assertEqual(check_r2_gpu0_draft_wlen3_body(GOOD_SYNTHETIC_SNIPPET), [])
        self.assertEqual(check_r3_prof_stage_tot_rows_2(GOOD_SYNTHETIC_SNIPPET), [])
        self.assertEqual(check_r4_down_combine_layerdump_guard(GOOD_SYNTHETIC_SNIPPET), [])

        mutants: List[Tuple[str, str, str, str]] = [
            ("M1_revert_b2_wlen3_block", "r1", "N == 2 && !b2_split_draft_env", "N == 2 && !b2_wlen3_ready && !b2_split_draft_env"),
            ("M2_drop_kdr1dst_check", "r1", "q4_dr0->wlogits_rows_ > kDr1Dst", "q4_dr0->wlogits_rows_ > dr0_dst"),
            ("M3_drop_rows1_2step", "r2", "sym_pp_draft_rows1_2step_dev_embed_argmax", "sym_pp_draft_rows1_step0_fused_argmax"),
            ("M4_ahead_pos_plus3", "r2", "q4_dr0->ahead_pos_ = pos_old + 2;", "q4_dr0->ahead_pos_ = pos_old + 3;"),
            ("M5_drop_toks2", "r2", "S[size_t(cur)].toks[2] =", "// dropped"),
            ("M6_drop_tot_rows_2", "r3", "tot_rows == 2 || ", ""),
            ("M7_drop_layerdump_guard", "r4", ' && []() noexcept { static const bool on = []() noexcept { const char* p = std::getenv("HERD_MUSA_LAYER_DUMP_POS"); return p && p[0] != 0; }(); return !on; }()', ""),
        ]
        checkers = {
            "r1": check_r1_gpu0_draft_gate,
            "r2": check_r2_gpu0_draft_wlen3_body,
            "r3": check_r3_prof_stage_tot_rows_2,
            "r4": check_r4_down_combine_layerdump_guard,
        }
        for name, target, old, new in mutants:
            mutated = GOOD_SYNTHETIC_SNIPPET.replace(old, new, 1)
            self.assertNotEqual(mutated, GOOD_SYNTHETIC_SNIPPET, f"mutant {name} failed to apply")
            errs = checkers[target](mutated)
            self.assertTrue(len(errs) > 0, f"mutant {name} was NOT caught by {target}")


if __name__ == "__main__":
    unittest.main()
