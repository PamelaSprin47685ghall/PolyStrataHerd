#!/usr/bin/env python3
"""Adversarial Static Contract & CCT Deadlock Oracle:
S80 PP2 Compact Draft-Vocab Split-lm_head Guard (`features/grouped-moe/src/seams.cpp`).

Root Cause Guarded:
  When `HERD_MUSA_DRAFT_VOCAB_MAP` / `HERD_MUSA_DRAFT_VOCAB_K` is active, GPU1's
  `sym_pp_draft_step_fused_argmax` (seams.cpp:12199) skips `sym_lmhead_run_gpu1`
  and runs compact 32K `musa_draft_lmhead_argmax_dispatch`. During Whole-Draft
  Graph recording/replay (`e->recording_ == true`), it ALSO skips
  `sym_lmhead_abort_gpu0_wait`, returns `true`, and disarms `wait_guard.armed` —
  leaving GPU0 spinning on its mailbox until its ~43.35s `clock64()` timeout on
  every neural draft beat (3 x 43.35s = 130.9s at 64K)!

Ordered Requirements (N = 4):
  R1_SOLO_DRAFT_SPLIT_GUARD :
      `musa_sym_pp_draft` MUST gate its GPU0 `sym_lmhead_launch_gpu0` split block
      with `!compact_draft_vocab_env_configured()` while preserving O-22b split
      for non-compact full-vocab mode.
  R2_B2_TIKTOK_SPLIT_GUARD :
      `musa_sym_pp_bgen_mtp_tiktok` MUST gate `b2_split_b` enablement with
      `!compact_draft_vocab_env_configured()` so opt-in `HERD_MUSA_B2_SPLIT_DRAFT=1`
      cannot trigger the same orphan GPU0 wait under compact 32K draft vocab.
  R3_CCT_32_ROW_HANDSHAKE_AND_MUTANT_ORACLE :
      C++20 CCT oracle over all 32 tuples of
      `(path in {solo_draft, b2_tiktok}) x (compact_dv) x (recording) x
       (split_env) x (ep2_ready)` verifying 0 orphan GPU0 waits with the guard and
      confirming the unguarded mutant triggers orphan GPU0 timeout on
      `compact_dv=true && recording=true`.
  R4_EXISTING_U3_LOCK_PRESERVATION :
      Preserve `HERD_MUSA_U3_EXPERTS` getenv count == 4 and
      `HERD_MUSA_U3_KEEP_U4_EDGES` getenv count == 1 in `seams.cpp`.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_s80_compact_draft_guard_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def strip_cpp_comments(src: str) -> str:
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


def extract_paren_group(src: str, open_idx: int) -> Tuple[str, int]:
    assert src[open_idx] == "("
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
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced parentheses")


def extract_brace_block(src: str, open_idx: int) -> Tuple[str, int]:
    assert src[open_idx] == "{"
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
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced braces")


def extract_function_body(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?<![\w~:.>])\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pre = m.start() - 1
        while pre >= 0 and src[pre].isspace():
            pre -= 1
        if pre >= 0 and src[pre] in ".=(,?!+-*/&|":
            continue
        _, after_p = extract_paren_group(src, m.end() - 1)
        j = after_p
        n = len(src)
        while j < n and src[j].isspace():
            j += 1
        while True:
            qm = re.match(r"(?:const|noexcept(?:\([^)]*\))?)\b", src[j:])
            if not qm:
                break
            j += qm.end()
            while j < n and src[j].isspace():
                j += 1
        if j < n and src[j] == "{":
            body, _ = extract_brace_block(src, j)
            return body
    return None


def find_enclosing_if_conditions(body: str, target_pos: int) -> List[str]:
    """Return all `if (<cond>) { ... }` condition strings whose brace block encloses `target_pos`."""
    conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", body):
        if m.start() >= target_pos:
            break
        try:
            cond_grp, after_c = extract_paren_group(body, m.end() - 1)
        except ValueError:
            continue
        j = after_c
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            try:
                _, end_b = extract_brace_block(body, j)
            except ValueError:
                continue
            if j < target_pos < end_b:
                conds.append(cond_grp[1:-1])
    return conds


CCT_ORACLE_CPP = r"""
#include <cstdio>
#include <cstdlib>

struct State {
    bool gpu0_waiting = false;
    bool gpu1_sent_x = false;
    bool gpu1_aborted = false;
};

// Mirrors sym_pp_draft_step_fused_argmax (seams.cpp:12199-12207)
static bool sim_gpu1_draft_step(State& st, int split_blocks, bool compact_dv, bool recording) {
    if (split_blocks > 0 && !compact_dv) {
        st.gpu1_sent_x = true;
        st.gpu0_waiting = false;
        return true;
    } else if (split_blocks > 0 && !recording) {
        st.gpu1_aborted = true;
        st.gpu0_waiting = false;
    }
    // Compact 32K or single-GPU argmax succeeds -> caller disarms wait_guard!
    return true;
}

static bool run_handshake(bool guarded, bool is_b2, bool compact_dv, bool recording,
                          bool split_env, bool ep2_ready) {
    State st{};
    const bool base_ok = split_env && !ep2_ready;
    const bool arm_split = guarded ? (base_ok && !compact_dv) : base_ok;
    const int split_blocks = arm_split ? 1024 : 0;

    bool wait_guard_armed = false;
    if (split_blocks > 0) {
        // Both musa_sym_pp_draft and b2_tiktok launch GPU0 wait when split_blocks > 0
        (void)is_b2;
        st.gpu0_waiting = true;
        wait_guard_armed = true;
    }
    const bool step_ok = sim_gpu1_draft_step(st, split_blocks, compact_dv, recording);
    if (step_ok) {
        // Matches seams.cpp:15667 (`wait_guard.armed = false;` on success)
        wait_guard_armed = false;
    }
    if (wait_guard_armed) {
        st.gpu1_aborted = true;
        st.gpu0_waiting = false;
    }
    // Returns true if an ORPHAN GPU0 WAIT (43.35s stall!) occurred.
    return st.gpu0_waiting;
}

int main() {
    int guarded_orphans = 0;
    int mutant_orphans = 0;
    for (int is_b2 = 0; is_b2 <= 1; ++is_b2) {
        for (int compact_dv = 0; compact_dv <= 1; ++compact_dv) {
            for (int recording = 0; recording <= 1; ++recording) {
                for (int split_env = 0; split_env <= 1; ++split_env) {
                    for (int ep2_ready = 0; ep2_ready <= 1; ++ep2_ready) {
                        const bool orphan_g = run_handshake(true, is_b2, compact_dv, recording, split_env, ep2_ready);
                        const bool orphan_m = run_handshake(false, is_b2, compact_dv, recording, split_env, ep2_ready);
                        if (orphan_g) {
                            std::fprintf(stderr,
                                         "FAIL: guarded path leaked orphan GPU0 wait (b2=%d dv=%d rec=%d env=%d ep2=%d)\n",
                                         is_b2, compact_dv, recording, split_env, ep2_ready);
                            ++guarded_orphans;
                        }
                        if (orphan_m) ++mutant_orphans;
                    }
                }
            }
        }
    }
    if (guarded_orphans != 0) return 1;
    // Both solo and B2 unguarded mutants MUST fail on (compact_dv=1, recording=1, split_env=1, ep2=0) -> 2 witnesses!
    if (mutant_orphans != 2) {
        std::fprintf(stderr, "FAIL: expected exactly 2 unguarded mutant orphan witnesses, got %d\n", mutant_orphans);
        return 2;
    }
    std::printf("COMPACT_DRAFT_SPLIT_GUARD_CCT_OK\n");
    return 0;
}
"""


class MusaS80CompactDraftSplitGuardTest(unittest.TestCase):
    def test_r1_musa_sym_pp_draft_gates_gpu0_split_off_when_compact_dv_configured(self) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)
        body = extract_function_body(clean, "musa_sym_pp_draft")
        self.assertIsNotNone(body, "musa_sym_pp_draft not found in features/grouped-moe/src/seams.cpp")
        assert body is not None

        launches = list(re.finditer(r"\bsym_lmhead_launch_gpu0\s*\(", body))
        self.assertGreaterEqual(len(launches), 1, "O-22b sym_lmhead_launch_gpu0 missing from musa_sym_pp_draft")
        for m in launches:
            conds = find_enclosing_if_conditions(body, m.start())
            combined = " && ".join(conds)
            self.assertRegex(
                combined,
                r"!\s*compact_draft_vocab_env_configured\s*\(\s*\)",
                "musa_sym_pp_draft arms sym_lmhead_launch_gpu0 without `!compact_draft_vocab_env_configured()` "
                "(causes 43.35s/beat GPU0 mailbox timeout stall under compact 32K draft vocab!)",
            )

    def test_r2_b2_tiktok_split_b_gates_off_when_compact_dv_configured(self) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        clean = strip_cpp_comments(raw)
        body = extract_function_body(clean, "musa_sym_pp_bgen_mtp_tiktok")
        self.assertIsNotNone(body, "musa_sym_pp_bgen_mtp_tiktok not found in features/grouped-moe/src/seams.cpp")
        assert body is not None

        assigns = list(re.finditer(r"\bb2_split_b\s*=\s*split_b\s*;", body))
        self.assertGreaterEqual(len(assigns), 1, "b2_split_b = split_b assignment not found in musa_sym_pp_bgen_mtp_tiktok")
        for m in assigns:
            conds = find_enclosing_if_conditions(body, m.start())
            combined = " && ".join(conds)
            self.assertRegex(
                combined,
                r"!\s*compact_draft_vocab_env_configured\s*\(\s*\)",
                "b2_split_b in musa_sym_pp_bgen_mtp_tiktok lacks `!compact_draft_vocab_env_configured()` guard",
            )

    def test_r3_cct_32_row_handshake_and_mutant_oracle(self) -> None:
        h = hashlib.sha256(CCT_ORACLE_CPP.encode("utf-8")).hexdigest()[:16]
        src_p = BUILD_CACHE / f"compact_dv_guard_{h}.cpp"
        bin_p = BUILD_CACHE / f"compact_dv_guard_{h}.bin"
        if not bin_p.exists():
            src_p.write_text(CCT_ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"Oracle compile failed:\n{comp.stderr}")
        run = subprocess.run([str(bin_p)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, f"Oracle failed:\n{run.stderr}\n{run.stdout}")
        self.assertIn("COMPACT_DRAFT_SPLIT_GUARD_CCT_OK", run.stdout)

    def test_r4_preserve_existing_u3_expert_static_locks(self) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        self.assertEqual(
            raw.count('std::getenv("HERD_MUSA_U3_EXPERTS")'),
            4,
            "HERD_MUSA_U3_EXPERTS getenv count must stay exactly 4 (wave x43 lock)",
        )
        self.assertEqual(
            raw.count('std::getenv("HERD_MUSA_U3_KEEP_U4_EDGES")'),
            1,
            "HERD_MUSA_U3_KEEP_U4_EDGES getenv count must stay exactly 1 (wave x64 lock)",
        )


if __name__ == "__main__":
    unittest.main()
