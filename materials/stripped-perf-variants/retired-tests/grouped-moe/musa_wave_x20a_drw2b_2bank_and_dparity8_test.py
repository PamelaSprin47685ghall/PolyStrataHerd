#!/usr/bin/env python3
"""Wave X20-A Independent Adversarial TDD Suite (pure CPU, no source edits, no remote GPU).

Ordered Requirement List (N = 4):
  R1_DEFER_DRWB_M8_AND_DPARITY_MAXG8_CONTRACT
  R2_DRW2B_2BANK_POKA_YOKE_PARTITION_CONTRACT
  R3_CPP20_EXHAUSTIVE_POKA_YOKE_2BANK_ORACLE
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

Targets features/grouped-moe/src/seams.cpp (Wave X20-A):
  1) keep_group_gpu1 defer_drwb expanded to m in [2..8], hit_n in [1..8] while
     preserving the m<=4 guard (hit_n<=4 && hit_n+m<=8) and every existing guard;
     use_dparity_pp expanded max_g<=4 -> max_g<=8 with all fail-closed guards.
  2) draft_group_and_maybe_launch_nxt sub_m>4 path supports 2-bank merged DRW2B:
     sequence-membership Poka-Yoke bucketing (hit_c0/hit_c1), drbt_slot & drbt_slot^1,
     +4 picks offsets, DRW2B/DRBT combinations, c1==1 handling, single ev_dr/wait,
     pending_drwb clear, and non_sub flush ordering after enqueue.
  3) C++20 UBSan exhaustive oracle over m in {5..8} x all is_sub/is_hit masks.
  4) 12 single-fault mutants on a clean canonical fixture killed by exact rule IDs.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def match_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_lambda_body(src: str, name: str) -> Tuple[Optional[str], Optional[int]]:
    idx = src.find(name)
    if idx < 0:
        return None, None
    p = src.find("(", idx)
    if p < 0:
        return None, None
    pe = match_delim(src, p, "(", ")")
    if pe < 0:
        return None, None
    b = src.find("{", pe + 1)
    if b < 0:
        return None, None
    be = match_delim(src, b, "{", "}")
    if be < 0:
        return None, None
    return src[b : be + 1], b


def extract_subm_gt4_region(body: str) -> str:
    blocks: List[str] = []
    for m in re.finditer(r"\bif\s*\(", body):
        open_p = body.find("(", m.start())
        close_p = match_delim(body, open_p, "(", ")")
        if close_p < 0:
            continue
        cond = body[open_p + 1 : close_p]
        if not re.search(r"\bsub_m\s*>\s*4\b", cond):
            continue
        b = body.find("{", close_p + 1)
        if b < 0:
            continue
        be = match_delim(body, b, "{", "}")
        if be < 0:
            continue
        blocks.append(body[m.start() : be + 1])
    return "\n".join(blocks)


def has_membership_partition_loop(region: str) -> bool:
    """Find a for-loop that compares hit_seqs membership against sub_seqs."""
    for m in re.finditer(r"\bfor\s*\(", region):
        open_p = region.find("(", m.start())
        close_p = match_delim(region, open_p, "(", ")")
        if close_p < 0:
            continue
        b = region.find("{", close_p + 1)
        if b < 0:
            continue
        be = match_delim(region, b, "{", "}")
        if be < 0:
            continue
        loop_txt = region[m.start() : be + 1]
        if ("hit_seqs" in loop_txt and "sub_seqs" in loop_txt and "==" in loop_txt):
            return True
    return False


def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    m_dp = re.search(r"\b(?:const\s+)?bool\s+use_dparity_pp\s*=\s*([^;]+);", clean)
    if not m_dp:
        errs.append(("R1_DPARITY_MAXG8_BOUND", "use_dparity_pp definition not found"))
        errs.append(("R1_DPARITY_GUARDS_MISSING", "use_dparity_pp definition not found"))
    else:
        expr = m_dp.group(1)
        if not re.search(r"\bmax_g\s*<=\s*8\b", expr) or re.search(r"\bmax_g\s*<=\s*4\b", expr):
            errs.append(("R1_DPARITY_MAXG8_BOUND",
                         f"use_dparity_pp must bound max_g <= 8 (not <= 4): `{' '.join(expr.split())[:160]}`"))
        for g in ("musa_gdn_dparity_pp_enabled", "fast_keep0", "fast_keep1",
                  "musa_leapquant_dparity_ready"):
            if not re.search(r"\b" + re.escape(g) + r"\b", expr):
                errs.append(("R1_DPARITY_GUARDS_MISSING",
                             f"use_dparity_pp missing guard `{g}`"))
        if not re.search(r"\be0\.rec_n_\s*>\s*0\b", expr):
            errs.append(("R1_DPARITY_GUARDS_MISSING", "use_dparity_pp missing guard `e0.rec_n_ > 0`"))
        if not re.search(r"\be1->rec_n_\s*>\s*0\b", expr):
            errs.append(("R1_DPARITY_GUARDS_MISSING", "use_dparity_pp missing guard `e1->rec_n_ > 0`"))

    m_dr = re.search(r"\b(?:const\s+)?bool\s+defer_drwb\s*=\s*([^;]+);", clean)
    if not m_dr:
        errs.append(("R1_DEFER_DRWB_M8_BOUND", "defer_drwb definition not found"))
        errs.append(("R1_DEFER_DRWB_M4_GUARD_MISSING", "defer_drwb definition not found"))
        errs.append(("R1_DEFER_DRWB_GUARDS_MISSING", "defer_drwb definition not found"))
    else:
        expr = m_dr.group(1)
        if not (re.search(r"\bm\s*<=\s*8\b", expr) or re.search(r"\bm\s*<\s*9\b", expr)):
            errs.append(("R1_DEFER_DRWB_M8_BOUND",
                         f"defer_drwb must allow m <= 8: `{' '.join(expr.split())[:160]}`"))
        if not (re.search(r"\bhit_n\s*<=\s*8\b", expr) or re.search(r"\bhit_n\s*<\s*9\b", expr)):
            errs.append(("R1_DEFER_DRWB_M8_BOUND",
                         f"defer_drwb must allow hit_n <= 8: `{' '.join(expr.split())[:160]}`"))
        if not (re.search(r"\bm\s*<=\s*4\b", expr) and re.search(r"\bhit_n\s*<=\s*4\b", expr)
                and re.search(r"\bhit_n\s*\+\s*m\s*<=\s*8\b", expr)):
            errs.append(("R1_DEFER_DRWB_M4_GUARD_MISSING",
                         "defer_drwb must preserve m <= 4 && hit_n <= 4 && hit_n + m <= 8 guard"))
        for g in ("pending_drwb", "defer_hn_copy", "musa_drw2b_enabled",
                  "herd_q4_drw2b_prep_all", "herd_q4_drw2b_attend_sub"):
            if not re.search(r"\b" + re.escape(g) + r"\b", expr):
                errs.append(("R1_DEFER_DRWB_GUARDS_MISSING",
                             f"defer_drwb missing guard `{g}`"))
    return errs


def audit_r2(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    body, _ = extract_lambda_body(clean, "draft_group_and_maybe_launch_nxt")
    if not body:
        return [("R2_DRW2B_SUBM_GT4_BRANCH_MISSING", "draft_group_and_maybe_launch_nxt not found")]

    region = extract_subm_gt4_region(body)
    if not region.strip():
        return [("R2_DRW2B_SUBM_GT4_BRANCH_MISSING", "sub_m > 4 branch not found")]

    if not re.search(r"pending_drwb\s*->\s*deferred", region):
        errs.append(("R2_DRW2B_SUBM_GT4_BRANCH_MISSING",
                     "sub_m > 4 branch does not consume pending_drwb->deferred"))

    if not has_membership_partition_loop(region) and not has_membership_partition_loop(body):
        errs.append(("R2_DRW2B_POKA_YOKE_PARTITION_MISSING",
                     "missing hit_seqs membership check against sub_seqs (blind [0..3] slice forbidden)"))

    if not re.search(r"drbt_slot\s*\^\s*1", region):
        errs.append(("R2_DRW2B_DUAL_BANK_MISSING",
                     "sub_m > 4 branch must use dual banks `drbt_slot` and `drbt_slot ^ 1`"))

    if not (re.search(r"ded_d_picks\s*\+\s*4", region)
            and re.search(r"ded_h_picks\s*\+\s*4", region)):
        errs.append(("R2_DRW2B_CHUNK1_OFFSET4_MISSING",
                     "chunk 1 must write `ded_d_picks + 4` and `ded_h_picks + 4`"))
    if not (re.search(r"sub_seqs\s*\+\s*4", region)
            and re.search(r"sub_toks\s*\+\s*4", region)):
        errs.append(("R2_DRW2B_CHUNK1_OFFSET4_MISSING",
                     "chunk 1 must pass `sub_seqs + 4` and `sub_toks + 4`"))

    if not (re.search(r"pending_drwb\s*->\s*deferred\s*=\s*false", region)
            and re.search(r"pending_drwb\s*->\s*hit_n\s*=\s*0", region)):
        errs.append(("R2_DRW2B_DEFERRED_CLEAR_MISSING",
                     "success path must clear `pending_drwb->deferred = false` and `hit_n = 0`"))

    m_ns = re.search(r"flush_slot_hn_off\s*\(\s*non_sub_idxs", region)
    m_first_enq = re.search(
        r"sym_pp_draft_(?:rows_and_batch|batch)_fused_argmax\s*\(|"
        r"sym_pp_draft_rows_batch\s*\(",
        region,
    )
    if not m_ns:
        errs.append(("R2_DRW2B_NONSUB_FLUSH_ORDER",
                     "sub_m > 4 combined path must flush non_sub_idxs hn_off after enqueue"))
    elif m_first_enq and m_ns.start() < m_first_enq.start():
        errs.append(("R2_DRW2B_NONSUB_FLUSH_ORDER",
                     "flush_slot_hn_off(non_sub_idxs[...]) called before DRW2B/DRBT enqueue"))

    if not re.search(r"sym_pp_draft_rows_and_batch_fused_argmax\s*\(", region):
        errs.append(("R2_DRW2B_DRW2B_CALL_MISSING",
                     "sub_m > 4 branch missing sym_pp_draft_rows_and_batch_fused_argmax call"))
    if not re.search(r"sym_pp_draft_batch_fused_argmax\s*\(", region):
        errs.append(("R2_DRW2B_DRBT_CALL_MISSING",
                     "sub_m > 4 branch missing sym_pp_draft_batch_fused_argmax call"))

    has_explicit_c1 = bool(re.search(r"c1\s*==\s*1|sub_m\s*==\s*5", region))
    has_generic_tail = bool(
        re.search(r"for\s*\(\s*int\s+base\s*=\s*4\s*;\s*base\s*<\s*sub_m\b", region)
        and re.search(
            r"for\s*\(\s*int\s+j\s*=\s*4\s*;\s*j\s*<\s*sub_m\s*;\s*\+\+j\s*\)[\s\S]{0,300}tail_toks\s*\[\s*j\s*-\s*4\s*\]",
            region,
        )
    )
    if not (has_explicit_c1 or has_generic_tail):
        errs.append(("R2_DRW2B_SUBM5_HANDLING_MISSING",
                     "sub_m == 5 (c1 == 1) or generic single-slot tail fallback missing"))

    if not re.search(r"\bwait_draft\s*\(", region):
        errs.append(("R2_DRW2B_SINGLE_WAIT_MISSING",
                     "combined 2-bank path must call wait_draft after single ev_dr"))

    if not re.search(r"\blaunch_draft_one\s*\(", region):
        errs.append(("R2_DRW2B_FALLBACK_TAIL_MISSING",
                     "chunk1 fallback single-slot launch_draft_one missing"))

    if not (re.search(r"\bflush_pending_drwb\s*\(", region)
            or re.search(r"\bflush_pending_drwb\s*\(", body)):
        errs.append(("R2_DRW2B_FALLBACK_FLUSH_MISSING",
                     "fallback flush_pending_drwb call missing in sub_m > 4 path"))

    return errs


def audit_all(src: str) -> List[Tuple[str, str]]:
    return audit_r1(src) + audit_r2(src)


ORACLE_CPP = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Partitioned {
    std::vector<int> hc0;
    std::vector<int> hc1;
};

static Partitioned partition_ref(int m, int sub_mask, int hit_mask) {
    std::vector<int> sub;
    for (int k = 0; k < m; ++k) {
        if (sub_mask & (1 << k)) sub.push_back(k);
    }
    Partitioned p;
    std::vector<int> orphans;
    for (int hs = 0; hs < m; ++hs) {
        if (!(hit_mask & (1 << hs))) continue;
        bool placed = false;
        for (int j = 0; j < (int)sub.size() && j < 4; ++j) {
            if (sub[j] == hs) { p.hc0.push_back(hs); placed = true; break; }
        }
        if (!placed) {
            for (int j = 4; j < (int)sub.size(); ++j) {
                if (sub[j] == hs) { p.hc1.push_back(hs); placed = true; break; }
            }
        }
        if (!placed) orphans.push_back(hs);
    }
    for (int hs : orphans) {
        if ((int)p.hc0.size() < 4) p.hc0.push_back(hs);
        else p.hc1.push_back(hs);
    }
    return p;
}

static bool contains(const std::vector<int>& v, int x) {
    for (int y : v) if (y == x) return true;
    return false;
}

int main() {
    long long feasible = 0;
    long long blind_violations = 0;
    for (int m = 5; m <= 8; ++m) {
        const int lim = 1 << m;
        for (int sm = 0; sm < lim; ++sm) {
            const int sub_m = __builtin_popcount((unsigned)sm);
            if (sub_m < 5 || sub_m > 8) continue;
            std::vector<int> sub;
            for (int k = 0; k < m; ++k) if (sm & (1 << k)) sub.push_back(k);
            for (int hm = 0; hm < lim; ++hm) {
                const int hit_n = __builtin_popcount((unsigned)hm);
                if (hit_n < 1 || hit_n > 8) continue;
                ++feasible;
                Partitioned p = partition_ref(m, sm, hm);
                const int h0 = (int)p.hc0.size();
                const int h1 = (int)p.hc1.size();
                const int c1 = sub_m - 4;
                if (h0 > 4 || h1 > 4) {
                    std::fprintf(stderr, "FATAL cap: m=%d sm=%x hm=%x h0=%d h1=%d\n", m, sm, hm, h0, h1);
                    return 1;
                }
                if (h0 + 4 > 8 || h1 + c1 > 8) {
                    std::fprintf(stderr, "FATAL sub cap: m=%d sm=%x hm=%x h0=%d h1=%d c1=%d\n", m, sm, hm, h0, h1, c1);
                    return 1;
                }
                // Every hit exactly once.
                std::vector<int> all = p.hc0;
                all.insert(all.end(), p.hc1.begin(), p.hc1.end());
                std::sort(all.begin(), all.end());
                if ((int)all.size() != hit_n) {
                    std::fprintf(stderr, "FATAL hit count: m=%d sm=%x hm=%x got=%zu want=%d\n", m, sm, hm, all.size(), hit_n);
                    return 1;
                }
                for (size_t i = 1; i < all.size(); ++i) {
                    if (all[i] == all[i - 1]) { std::fprintf(stderr, "FATAL dup hit\n"); return 1; }
                }
                // Causality: every sub slot that is a hit must stay in its own chunk's hit set.
                for (int j = 0; j < (int)sub.size(); ++j) {
                    const int s = sub[j];
                    if (!(hm & (1 << s))) continue;
                    if (j < 4) {
                        if (!contains(p.hc0, s)) {
                            std::fprintf(stderr, "FATAL causality c0: m=%d sm=%x hm=%x s=%d\n", m, sm, hm, s);
                            return 1;
                        }
                        if (contains(p.hc1, s)) {
                            std::fprintf(stderr, "FATAL cross-chunk hit c0: s=%d\n", s);
                            return 1;
                        }
                    } else {
                        if (!contains(p.hc1, s)) {
                            std::fprintf(stderr, "FATAL causality c1: m=%d sm=%x hm=%x s=%d\n", m, sm, hm, s);
                            return 1;
                        }
                        if (contains(p.hc0, s)) {
                            std::fprintf(stderr, "FATAL cross-chunk hit c1: s=%d\n", s);
                            return 1;
                        }
                    }
                }
                // Blind [0..3] split witness: hits sorted by slot id; if a hit for sub0..3 slot
                // falls at hit index >= 4, naive slice puts it into chunk1 -> causality break.
                std::vector<int> hits;
                for (int k = 0; k < m; ++k) if (hm & (1 << k)) hits.push_back(k);
                for (int hi = 0; hi < (int)hits.size(); ++hi) {
                    const int hs = hits[hi];
                    for (int j = 0; j < (int)sub.size() && j < 4; ++j) {
                        if (sub[j] == hs && hi >= 4) {
                            ++blind_violations;
                            break;
                        }
                    }
                }
            }
        }
    }
    // Adversarial witness: m=8, slot0 non_sub+hit, slots1..6 sub (slots1..5 also hit).
    const int m = 8;
    const int sm = 0b11111110;  // slots 1..7 sub (sub_m=7)
    const int hm = 0b00111111;  // slots 0..5 hit (slot0 non_sub, slots1..5 sub)
    Partitioned w = partition_ref(m, sm, hm);
    if (w.hc0.size() != 4 || w.hc1.size() != 2) {
        std::fprintf(stderr, "FATAL adversarial witness counts h0=%zu h1=%zu\n", w.hc0.size(), w.hc1.size());
        return 1;
    }
    if (!contains(w.hc1, 0) || !contains(w.hc0, 1) || !contains(w.hc0, 4) || !contains(w.hc1, 5)) {
        std::fprintf(stderr, "FATAL adversarial witness membership\n");
        return 1;
    }
    if (blind_violations == 0) {
        std::fprintf(stderr, "FATAL blind split witness not found\n");
        return 1;
    }
    std::printf("X20A_ORACLE_OK feasible=%lld blind_violations=%lld\n", feasible, blind_violations);
    return 0;
}
"""


class TestWaveX20A(unittest.TestCase):
    def _audit_live(self) -> List[Tuple[str, str]]:
        return audit_all(SEAMS.read_text(encoding="utf-8", errors="replace"))

    def test_r1_live_defer_drwb_m8_and_dparity_maxg8(self) -> None:
        errs = [e for e in self._audit_live() if e[0].startswith("R1_")]
        if errs:
            self.fail("R1 live contract violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs))

    def test_r2_live_drw2b_2bank_poka_yoke(self) -> None:
        errs = [e for e in self._audit_live() if e[0].startswith("R2_")]
        if errs:
            self.fail("R2 live contract violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs))

    def test_r3_cpp20_exhaustive_poka_yoke_2bank_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="herd_x20a_oracle_") as td:
            src = Path(td) / "oracle.cpp"
            exe = Path(td) / "oracle"
            src.write_text(ORACLE_CPP, encoding="utf-8")
            cp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 str(src), "-o", str(exe)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(cp.returncode, 0, f"oracle compile failed:\n{cp.stderr[:1200]}")
            rr = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(rr.returncode, 0, f"oracle failed:\nSTDOUT:{rr.stdout}\nSTDERR:{rr.stderr}")
            self.assertIn("X20A_ORACLE_OK", rr.stdout)

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        clean_errors = audit_all(CLEAN_FIXTURE)
        self.assertEqual(clean_errors, [], f"clean fixture must have 0 violations: {clean_errors}")

        mutants = build_mutants(CLEAN_FIXTURE)
        self.assertGreaterEqual(len(mutants), 10)
        for name, mutated, want_rule in mutants:
            rules = [r for r, _ in audit_all(mutated)]
            self.assertIn(want_rule, rules,
                          f"mutant {name} escaped expected rule {want_rule}; got {sorted(set(rules))}")


CLEAN_FIXTURE = r"""
bool contract_fixture(const Qwen4& e0, Qwen4* e1, int max_g, bool fast_keep0, bool fast_keep1) {
    const bool use_dparity_pp =
        (max_g <= 8) && musa_gdn_dparity_pp_enabled() && e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
        q4_0 != nullptr && q4_1 != nullptr && fast_keep0 && fast_keep1 &&
        musa_leapquant_dparity_ready();

    struct PendingDrwbMerge {
        int hit_n = 0;
        int hit_seqs[8]{};
        int32_t hit_tok1[8]{};
        int64_t hit_pos[8]{};
        int hit_k[8]{};
        bool deferred = false;
    };

    auto keep_group_gpu1 = [&](PendingDrwbMerge* pending_drwb, bool defer_hn_copy, int hit_n, int m) {
        const bool defer_drwb =
            pending_drwb && defer_hn_copy && musa_drw2b_enabled() &&
            herd_q4_drw2b_prep_all && herd_q4_drw2b_attend_sub &&
            hit_n >= 1 && hit_n <= 8 && m >= 2 && m <= 8 &&
            (m <= 4 ? (hit_n <= 4 && hit_n + m <= 8) : true);
        if (defer_drwb) {
            pending_drwb->hit_n = hit_n;
            pending_drwb->deferred = true;
        }
    };

    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt,
                                                DeferredGroupStateRestore* defer_st1,
                                                PendingDrwbMerge* pending_drwb,
                                                auto&& on_gpu1_queued) {
        if (sub_m > 4) {
            if (pending_drwb && pending_drwb->deferred && pending_drwb->hit_n >= 1) {
                int hit_c0[4], hit_c1[4];
                int h0 = 0, h1 = 0;
                for (int i = 0; i < pending_drwb->hit_n; ++i) {
                    const int hs = pending_drwb->hit_seqs[i];
                    bool placed = false;
                    for (int j = 0; j < 4; ++j) {
                        if (sub_seqs[j] == hs) { hit_c0[h0++] = hs; placed = true; break; }
                    }
                    if (!placed) {
                        for (int j = 4; j < sub_m; ++j) {
                            if (sub_seqs[j] == hs) { hit_c1[h1++] = hs; placed = true; break; }
                        }
                    }
                    if (!placed) {
                        if (h0 < 4) hit_c0[h0++] = hs; else hit_c1[h1++] = hs;
                    }
                }
                if (h0 > 0) {
                    sym_pp_draft_rows_and_batch_fused_argmax(q4_1, hit_c0, hit_tok1_c0, hit_pos_c0, h0,
                        sub_seqs, sub_toks, sub_hn_offs, 4, ded_d_picks, ded_h_picks, drbt_slot);
                } else {
                    sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, 4, ded_d_picks, ded_h_picks,
                        drbt_slot, false, any_def0 ? sub_hn_offs : nullptr);
                }
                const int c1 = sub_m - 4;
                if (c1 >= 2) {
                    bool chunk1_ok = false;
                    if (h1 > 0) {
                        chunk1_ok = sym_pp_draft_rows_and_batch_fused_argmax(q4_1, hit_c1, hit_tok1_c1, hit_pos_c1, h1,
                            sub_seqs + 4, sub_toks + 4, sub_hn_offs + 4, c1, ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1);
                    } else {
                        chunk1_ok = sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs + 4, sub_toks + 4, c1,
                            ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1, false, any_def1 ? sub_hn_offs + 4 : nullptr);
                    }
                    if (chunk1_ok) {
                        pending_drwb->deferred = false;
                        pending_drwb->hit_n = 0;
                        for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                        packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2Bx2 completion");
                        wait_draft("wait DRW2Bx2 completion");
                        return;
                    }
                } else if (c1 == 1) {
                    pending_drwb->deferred = false;
                    pending_drwb->hit_n = 0;
                    launch_draft_one(sub_idxs[4], dr_base, 0);
                    wait_draft("wait chunk1 single");
                    return;
                }
            }
            flush_pending_drwb(pending_drwb);
            if (sub_m >= 2 && sub_m <= 4) {
                sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, 4, ded_d_picks, ded_h_picks, drbt_slot);
            }
        }
    };
    return use_dparity_pp;
}
"""


OLD_PARTITION_LOOP = """for (int i = 0; i < pending_drwb->hit_n; ++i) {
                    const int hs = pending_drwb->hit_seqs[i];
                    bool placed = false;
                    for (int j = 0; j < 4; ++j) {
                        if (sub_seqs[j] == hs) { hit_c0[h0++] = hs; placed = true; break; }
                    }
                    if (!placed) {
                        for (int j = 4; j < sub_m; ++j) {
                            if (sub_seqs[j] == hs) { hit_c1[h1++] = hs; placed = true; break; }
                        }
                    }
                    if (!placed) {
                        if (h0 < 4) hit_c0[h0++] = hs; else hit_c1[h1++] = hs;
                    }
                }"""

BLIND_PARTITION_LOOP = """for (int i = 0; i < pending_drwb->hit_n; ++i) {
                    const int hs = pending_drwb->hit_seqs[i];
                    if (i < 4) hit_c0[h0++] = hs; else hit_c1[h1++] = hs;
                }"""


def build_mutants(base: str) -> List[Tuple[str, str, str]]:
    mut: List[Tuple[str, str, str]] = []

    # M01: d_parity bound back to max_g <= 4.
    mut.append(("M01_DPARITY_BACK_TO_MAXG4",
                base.replace("(max_g <= 8)", "(max_g <= 4)"),
                "R1_DPARITY_MAXG8_BOUND"))

    # M02: drop musa_leapquant_dparity_ready() guard.
    mut.append(("M02_DPARITY_DROP_READY_GUARD",
                base.replace(" &&\n        musa_leapquant_dparity_ready()", ""),
                "R1_DPARITY_GUARDS_MISSING"))

    # M03: defer_drwb bounds back to <=4.
    mut.append(("M03_DEFER_DRWB_BACK_TO_M4",
                base.replace("hit_n >= 1 && hit_n <= 8 && m >= 2 && m <= 8",
                             "hit_n >= 1 && hit_n <= 4 && m >= 2 && m <= 4"),
                "R1_DEFER_DRWB_M8_BOUND"))

    # M04: drop the m<=4 guard clause.
    mut.append(("M04_DEFER_DRWB_DROP_M4_GUARD",
                base.replace("(m <= 4 ? (hit_n <= 4 && hit_n + m <= 8) : true)", "true"),
                "R1_DEFER_DRWB_M4_GUARD_MISSING"))

    # M05: drop herd_q4_drw2b_prep_all guard.
    mut.append(("M05_DEFER_DRWB_DROP_PREPALL",
                base.replace("herd_q4_drw2b_prep_all && ", ""),
                "R1_DEFER_DRWB_GUARDS_MISSING"))

    # M06: reuse same DRBT bank for both chunks.
    mut.append(("M06_DRW2B_REUSE_SAME_BANK",
                base.replace("drbt_slot ^ 1", "drbt_slot"),
                "R2_DRW2B_DUAL_BANK_MISSING"))

    # M07: blind hit_seqs[0..3] split ignoring sub membership.
    mut.append(("M07_DRW2B_BLIND_HIT_SPLIT",
                base.replace(OLD_PARTITION_LOOP, BLIND_PARTITION_LOOP),
                "R2_DRW2B_POKA_YOKE_PARTITION_MISSING"))

    # M08: chunk1 forgets +4 offset on ded_d_picks/ded_h_picks.
    mut.append(("M08_DRW2B_CHUNK1_NO_OFFSET4",
                base.replace("ded_d_picks + 4, ded_h_picks + 4", "ded_d_picks, ded_h_picks"),
                "R2_DRW2B_CHUNK1_OFFSET4_MISSING"))

    # M09: success path fails to clear pending_drwb.
    mut.append(("M09_DRW2B_NO_DEFERRED_CLEAR",
                base.replace("pending_drwb->deferred = false;", "")
                    .replace("pending_drwb->hit_n = 0;", ""),
                "R2_DRW2B_DEFERRED_CLEAR_MISSING"))

    # M10: non_sub flush moved before DRW2B enqueue.
    early_flush = """if (pending_drwb && pending_drwb->deferred && pending_drwb->hit_n >= 1) {
                for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                int hit_c0[4], hit_c1[4];"""
    m10 = base.replace(
        "if (pending_drwb && pending_drwb->deferred && pending_drwb->hit_n >= 1) {\n                int hit_c0[4], hit_c1[4];",
        early_flush,
    ).replace("                        for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);\n", "")
    mut.append(("M10_DRW2B_EARLY_NONSUB_FLUSH", m10, "R2_DRW2B_NONSUB_FLUSH_ORDER"))

    # M11: sub_m == 5 / c1 == 1 handling removed.
    mut.append(("M11_DRW2B_DROP_SUBM5_PATH",
                base.replace("c1 == 1", "c1 == 99"),
                "R2_DRW2B_SUBM5_HANDLING_MISSING"))

    # M12: wait_draft removed from combined path.
    mut.append(("M12_DRW2B_MISSING_WAIT_DRAFT",
                base.replace("wait_draft(", "wait_draft_bogus("),
                "R2_DRW2B_SINGLE_WAIT_MISSING"))

    return mut


if __name__ == "__main__":
    unittest.main()
