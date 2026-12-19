#!/usr/bin/env python3
"""Wave X47 DF2 hot-tail prepare discriminator contract (static, read-only).

Audits `features/grouped-moe/src/seams.cpp` only; never compiles or touches remote.

Locks:
  1. `HERD_MUSA_DF2_HOTTAIL_PREPARE` is fail-closed opt-in default OFF:
     unset/empty/'0' -> false, '1' -> true, any other value prints FATAL and aborts.
  2. `musa_sym_pp_bgen_df2_tiktok` calls `herd_q4_hot_tail_prepare_single` only
     behind the gate `musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single`.
  3. The prepare block sits after the per-slot owner binding/duplicate-slot guard
     and before the first beat loop (`for (int beat = 0; beat < max_beats; ++beat)`).
  4. Both cards are prepared per slot with the MTP-consistent position lookup:
     `(st_slot.seq == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(st_slot.seq)].pos`
     and the e1 analog.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

GATE_FN = "musa_df2_hot_tail_prepare_enabled"
BEAT_FN = "musa_sym_pp_bgen_df2_tiktok"
ENV_NAME = "HERD_MUSA_DF2_HOTTAIL_PREPARE"


def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?"
        rf"(?:[A-Za-z_]\w*::)*\b{re.escape(name)}\s*\("
    )
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        return src[ls : rb + 1]
    return None


def extract_gate_block(beat: str) -> Optional[str]:
    needle = "if (musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single) {"
    i = beat.find(needle)
    if i < 0:
        return None
    lb = beat.find("{", i)
    rb = find_matching(beat, lb, "{", "}")
    if rb < 0:
        return None
    return beat[i : rb + 1]


def audit_gate(fn: Optional[str]) -> List[str]:
    errs: List[str] = []
    if not fn:
        return ["MISSING_GATE_FN"]
    if f'getenv("{ENV_NAME}")' not in fn:
        errs.append("GATE_ENV_MISSING")
    if "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;" not in fn:
        errs.append("GATE_DEFAULT_OFF_MISSING")
    if "if (v[0] == '1' && v[1] == '\\0') return true;" not in fn:
        errs.append("GATE_ON_MISSING")
    if "std::abort();" not in fn or "FATAL" not in fn or "refusing to guess" not in fn:
        errs.append("GATE_FAILCLOSED_MISSING")
    return errs


def audit_beat(beat: Optional[str]) -> List[str]:
    errs: List[str] = []
    if not beat:
        return ["MISSING_BEAT_FN"]
    call = "herd_q4_hot_tail_prepare_single"
    total_calls = len(re.findall(r"\b" + call + r"\s*\(", beat))
    block = extract_gate_block(beat)
    if block is None:
        return ["PREPARE_GATE_BLOCK_MISSING"]
    in_block = len(re.findall(r"\b" + call + r"\s*\(", block))
    if total_calls != in_block:
        errs.append("UNGUARDED_PREPARE_CALL")
    if in_block != 2:
        errs.append(f"EXPECTED_TWO_PREPARE_CALLS_GOT_{in_block}")
    guard_anchor = "if (S[0].df2_slot == S[1].df2_slot) return false;"
    gi = beat.find(guard_anchor)
    bi = beat.find("if (musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single) {")
    li = beat.find("for (int beat = 0; beat < max_beats; ++beat)")
    if gi < 0:
        errs.append("SLOT_GUARD_MISSING")
    if bi < 0:
        errs.append("PREPARE_BLOCK_MISSING")
    if li < 0:
        errs.append("BEAT_LOOP_MISSING")
    if gi >= 0 and bi >= 0 and not (gi < bi):
        errs.append("PREPARE_BEFORE_SLOT_GUARD")
    if bi >= 0 and li >= 0 and not (bi < li):
        errs.append("PREPARE_AFTER_BEAT_LOOP")
    if "(st_slot.seq == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(st_slot.seq)].pos" not in block:
        errs.append("P0_POS_FORMULA_MISSING")
    if "(st_slot.seq == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(st_slot.seq)].pos" not in block:
        errs.append("P1_POS_FORMULA_MISSING")
    if "herd_q4_hot_tail_prepare_single(&e0, st_slot.seq, p0);" not in block:
        errs.append("GPU0_PREPARE_CALL_MISSING")
    if "herd_q4_hot_tail_prepare_single(e1, st_slot.seq, p1);" not in block:
        errs.append("GPU1_PREPARE_CALL_MISSING")
    return errs


GOOD_GATE = """
static bool musa_df2_hot_tail_prepare_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_HOTTAIL_PREPARE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
        if (v[0] == '1' && v[1] == '\\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_DF2_HOTTAIL_PREPARE='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\\n",
                     v);
        std::abort();
    }();
    return on;
}
"""

GOOD_BEAT = """
bool musa_sym_pp_bgen_df2_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                 const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (S[0].df2_slot == S[1].df2_slot) return false;
    if (musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single) {
        int prep_prev_dev = 0;
        (void)cudaGetDevice(&prep_prev_dev);
        for (const Df2TikSlot& st_slot : S) {
            const int64_t p0 = (st_slot.seq == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(st_slot.seq)].pos;
            const int64_t p1 = (st_slot.seq == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(st_slot.seq)].pos;
            (void)cudaSetDevice(0);
            herd_q4_hot_tail_prepare_single(&e0, st_slot.seq, p0);
            (void)cudaSetDevice(1);
            herd_q4_hot_tail_prepare_single(e1, st_slot.seq, p1);
        }
        (void)cudaSetDevice(prep_prev_dev);
    }
    for (int beat = 0; beat < max_beats; ++beat) { }
    return true;
}
"""


class X47HotTailPrepareGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        cls.clean = strip_cpp_comments(raw)
        cls.gate_fn = extract_function(cls.clean, GATE_FN)
        cls.beat_fn = extract_function(cls.clean, BEAT_FN)

    def test_gate_parser_present_and_failclosed(self) -> None:
        self.assertEqual(audit_gate(self.gate_fn), [])
        self.assertFalse(self.gate_fn.startswith("bool "))  # static helper

    def test_default_off_and_prepare_calls_guarded_before_first_beat(self) -> None:
        self.assertEqual(audit_beat(self.beat_fn), [])

    def test_no_unguarded_prepare_call_in_beat(self) -> None:
        block = extract_gate_block(self.beat_fn)
        assert block is not None
        outside = self.beat_fn.replace(block, "")
        self.assertNotIn("herd_q4_hot_tail_prepare_single", outside)

    def test_good_fixture_passes_and_mutants_are_killed(self) -> None:
        self.assertEqual(audit_gate(extract_function(GOOD_GATE, GATE_FN)), [])
        self.assertEqual(audit_beat(extract_function(GOOD_BEAT, BEAT_FN)), [])

        # M1: drop fail-closed abort
        m1 = GOOD_GATE.replace("std::abort();", "return false;")
        self.assertIn("GATE_FAILCLOSED_MISSING", audit_gate(extract_function(m1, GATE_FN)))

        # M2: flip default to ON for unset/empty
        m2 = GOOD_GATE.replace("if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;",
                               "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return true;")
        self.assertIn("GATE_DEFAULT_OFF_MISSING", audit_gate(extract_function(m2, GATE_FN)))

        # M3: gate removed (call becomes unguarded) -> count mismatch
        m3 = GOOD_BEAT.replace("if (musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single) {",
                               "if (true) {")
        self.assertIn("PREPARE_GATE_BLOCK_MISSING", audit_beat(extract_function(m3, BEAT_FN)))

        # M4: prepare block moved before duplicate-slot guard
        guard = "    if (S[0].df2_slot == S[1].df2_slot) return false;\n"
        block_start = GOOD_BEAT.find("    if (musa_df2_hot_tail_prepare_enabled()")
        block_end = GOOD_BEAT.find("    for (int beat = 0;")
        block_txt = GOOD_BEAT[block_start:block_end]
        m4 = GOOD_BEAT.replace(guard + block_txt, block_txt + guard)
        self.assertIn("PREPARE_BEFORE_SLOT_GUARD", audit_beat(extract_function(m4, BEAT_FN)))

        # M5: drop GPU1 prepare call
        m5 = GOOD_BEAT.replace("herd_q4_hot_tail_prepare_single(e1, st_slot.seq, p1);", "")
        self.assertIn("EXPECTED_TWO_PREPARE_CALLS_GOT_1", audit_beat(extract_function(m5, BEAT_FN)))


if __name__ == "__main__":
    unittest.main()
