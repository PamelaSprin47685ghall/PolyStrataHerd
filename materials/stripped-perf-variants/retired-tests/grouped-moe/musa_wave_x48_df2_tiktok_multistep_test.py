#!/usr/bin/env python3
"""Wave X48 DF2 dual Tik-Tok overlap + multi-step draft contract (static).

Audits `features/grouped-moe/src/seams.cpp`:
  1. `HERD_MUSA_DF2_DUAL_NDRAFT` parser is fail-closed (default 1, valid 1..7, invalid abort).
  2. Multi-step snap layout uses `use_multi_snap` / `s_i == 0 ? e.snap_ : e.step_snap_` (no idx==0 routing).
  3. Tik-Tok prime and steady order: stage1(nxt) is enqueued before draft_finish/stage0(cur), mb swap present.
  4. Per-slot offered/accepted counters and `[herd-df2-dual] stats:` stderr summary.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

PARSER_FN = "musa_df2_dual_ndraft"
BEAT_FN = "musa_sym_pp_bgen_df2_tiktok"


def strip_cpp_comments(src: str) -> str:
    out: list[str] = []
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


def _find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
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


def extract_function(src: str, name: str) -> str | None:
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
        rp = _find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = _find_matching(src, lb, "{", "}")
        if rb >= 0:
            return src[ls : rb + 1]
    return None


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.S) is not None


def audit_parser(fn: str | None) -> list[str]:
    errs: list[str] = []
    if not fn:
        return ["E_PARSER_MISSING"]
    if 'getenv("HERD_MUSA_DF2_DUAL_NDRAFT")' not in fn:
        errs.append("E_PARSER_ENV")
    if not _has(r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\)\s*return\s+1\s*;", fn):
        errs.append("E_PARSER_DEFAULT_1")
    if not _has(r"v\[0\]\s*>=\s*'1'\s*&&\s*v\[0\]\s*<=\s*'7'\s*&&\s*v\[1\]\s*==\s*'\\0'", fn):
        errs.append("E_PARSER_RANGE")
    if "std::abort();" not in fn or "FATAL" not in fn or "refusing to guess" not in fn:
        errs.append("E_PARSER_FAILCLOSED")
    return errs


def audit_beat(fn: str | None) -> list[str]:
    errs: list[str] = []
    if not fn:
        return ["E_BEAT_MISSING"]
    if "use_multi_snap" not in fn:
        errs.append("E_MULTI_SNAP_FLAG")
    if not _has(r"\(\(s_i\s*==\s*0\)\s*\?\s*e0\.snap_\s*:\s*e0\.step_snap_\)", fn):
        errs.append("E_MULTI_SNAP_E0")
    if not _has(r"\(\(s_i\s*==\s*0\)\s*\?\s*e1->snap_\s*:\s*e1->step_snap_\)", fn):
        errs.append("E_MULTI_SNAP_E1")
    if "0x200 + s_i" not in fn:
        errs.append("E_MULTI_SNAP_KEY")
    if re.search(r"\bidx\s*==\s*0\b", fn):
        errs.append("E_IDX_ROUTE")

    if not _has(r"for\s*\(\s*int\s+turn\s*=\s*0\s*;\s*turn\s*<\s*2\s*;\s*\+\+turn\s*\)", fn):
        errs.append("E_TURN_LOOP")
    if "std::swap(mb_cur, mb_nxt);" not in fn:
        errs.append("E_MB_SWAP")
    if "for (int beat = 0; beat < max_beats; ++beat)" not in fn:
        errs.append("E_BEAT_HEADER")

    p_s0 = fn.find("sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1")
    p_s1 = fn.find("sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, true, 0, 0")
    p_s2 = fn.find("sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0")
    if min(p_s0, p_s1, p_s2) < 0 or not (p_s0 < p_s1 < p_s2):
        errs.append("E_PRIME_ORDER")

    # Steady overlap: stage1(nxt) enqueued before draft finish and before stage0(cur).
    p_st1nxt = fn.find("sym_pp_window_stage1(e1, nxt.toks, nxt.wlen")
    p_fin = fn.find("df2_finish_guess(cur, true);")
    p_st0cur = fn.find("sym_pp_window_stage0(&e0, cur.toks, cur.wlen, nullptr, mb_cur, mb_nxt")
    if p_st1nxt < 0 or p_fin < 0 or p_st0cur < 0:
        errs.append("E_STEADY_ANCHORS")
    elif not (p_st1nxt < p_fin < p_st0cur):
        errs.append("E_STEADY_ORDER")

    if "cur.total_drafted +=" not in fn or "cur.total_accepted +=" not in fn:
        errs.append("E_STATS_ACCUM")
    if "[herd-df2-dual] stats:" not in fn or "req_nd=%d eff_nd=%d" not in fn:
        errs.append("E_STATS_LOG")
    if "for (int nd = eff_ndraft; nd >= 1; --nd)" not in fn:
        errs.append("E_CLAMP")
    if "const bool more_beats = (beat + 1 < max_beats);" not in fn:
        errs.append("E_MORE_BEATS")
    if "pending_stage0[2] = {false, true}" not in fn:
        errs.append("E_PENDING_INIT")
    if "pending_stage0[turn ^ 1]" not in fn or "pending_stage0[turn] = true;" not in fn:
        errs.append("E_PENDING_TRI")
    return errs


class X48Df2TiktokMultistepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        cls.clean = strip_cpp_comments(raw)
        cls.parser_fn = extract_function(cls.clean, PARSER_FN)
        cls.beat_fn = extract_function(cls.clean, BEAT_FN)

    def test_parser_failclosed(self) -> None:
        self.assertEqual(audit_parser(self.parser_fn), [])

    def test_multistep_layout_and_overlap(self) -> None:
        self.assertEqual(audit_beat(self.beat_fn), [])

    def test_mutants_killed(self) -> None:
        assert self.parser_fn is not None and self.beat_fn is not None

        # M1: parser default changed from 1 to 0
        bad_p = self.parser_fn.replace("return 1;", "return 0;", 1)
        self.assertIn("E_PARSER_DEFAULT_1", audit_parser(bad_p))

        # M2: range check removed
        bad_p2 = self.parser_fn.replace(
            "if (v[0] >= '1' && v[0] <= '7' && v[1] == '\\0')", "if (v[0] >= '0')"
        )
        self.assertIn("E_PARSER_RANGE", audit_parser(bad_p2))

        # M3: mb swap removed
        bad_b = self.beat_fn.replace("std::swap(mb_cur, mb_nxt);", "")
        self.assertIn("E_MB_SWAP", audit_beat(bad_b))

        # M4: multi-snap e0 slot0 uses step_snap only
        bad_b2 = self.beat_fn.replace(
            "((s_i == 0) ? e0.snap_ : e0.step_snap_)", "e0.step_snap_"
        )
        self.assertIn("E_MULTI_SNAP_E0", audit_beat(bad_b2))

        # M5: stage1(nxt) moved after draft_finish by deleting it
        bad_b3 = self.beat_fn.replace(
            "sym_pp_window_stage1(e1, nxt.toks, nxt.wlen", "sym_pp_window_stage1_disabled(e1, nxt.toks, nxt.wlen"
        )
        self.assertIn("E_STEADY_ANCHORS", audit_beat(bad_b3))

        # M6: burst boundary guard relaxed (always prepare next window)
        bad_b4 = self.beat_fn.replace(
            "const bool more_beats = (beat + 1 < max_beats);", "const bool more_beats = true;"
        )
        self.assertIn("E_MORE_BEATS", audit_beat(bad_b4))


if __name__ == "__main__":
    unittest.main()
