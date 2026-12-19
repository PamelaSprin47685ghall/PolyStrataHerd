#!/usr/bin/env python3
"""Wave X15-B Independent Adversarial QA Suite.

Ordered Requirement List (N = 4):
  R1_GR_FUSE_PREP_DOWN_DEFAULT1_R2ONLY_FAILCLOSED
  R2_PACKED_TIKTOK_N4_TO_16_MULTIGROUP_CONTRACT
  R3_MULTIGROUP_TIKTOK_BEHAVIORAL_ORACLE
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++ harnesses + fail-closed subprocess CCT +
C++20 multi-group Tik-Tok behavioral simulator/oracle over N in {4..16} + 11 surgical mutants).
Never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x15b_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Lightweight C++ lexical helpers (string/comment safe)
# ---------------------------------------------------------------------------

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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_pos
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?\b{re.escape(name)}\s*\(")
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
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?(?:override\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        prev_nl = src.rfind("\n", 0, max(0, start - 1))
        prev_ln = src[prev_nl + 1 : start].strip() if prev_nl >= 0 else ""
        if prev_ln.startswith("template"):
            start = prev_nl + 1
        return src[start : rb + 1]
    return None


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter",
             "-Wno-unused-function", "-o", str(bin_p), str(src_p)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed ({tag}):\n{res.stderr}\n{res.stdout}")
    return bin_p


# =============================================================================
# R1: HERD_MUSA_GR_FUSE_PREP_DOWN Default=1 (R==2 only; "2" = compat alias) Fail-Closed CCT
# =============================================================================

R1_FPD_COORDS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset_default1_r2only", None, 1),
    ("empty_default1_r2only", "", 1),
    ("explicit_2_alias1", "2", 1),
    ("explicit_1", "1", 1),
    ("explicit_0", "0", 0),
    ("bad_3", "3", None),
    ("bad_neg1", "-1", None),
    ("bad_true", "true", None),
    ("bad_02", "02", None),
    ("bad_space", "2 ", None),
    ("bad_alpha", "abc", None),
)


def audit_r1_gr_fuse_prep_down(repack_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(repack_src)
    fn = extract_function(clean, "imma_musa_gr_fuse_prep_down_mode")
    if fn is None:
        return [("R1_FN_MISSING", "imma_musa_gr_fuse_prep_down_mode missing in imma_repack.hip")]

    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + fn + "\n"
        + 'int main() { std::printf("VAL=%d\\n", imma_musa_gr_fuse_prep_down_mode()); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, "x15b_r1_fpd")
    for label, val, exp in R1_FPD_COORDS:
        env = dict(os.environ)
        env.pop("HERD_MUSA_GR_FUSE_PREP_DOWN", None)
        if val is not None:
            env["HERD_MUSA_GR_FUSE_PREP_DOWN"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
        if exp is None:
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
            if r.returncode == 0 or not aborted:
                errs.append(("R1_INVALID_ACCEPTED", f"{label} ({val!r}) did not abort! rc={r.returncode} out={r.stdout!r}"))
            elif not r.stderr.strip():
                errs.append(("R1_INVALID_SILENT", f"{label} ({val!r}) aborted without stderr"))
        else:
            if r.returncode != 0 or f"VAL={exp}" not in r.stdout:
                errs.append((
                    "R1_DEFAULT_MISMATCH",
                    f"{label} ({val!r}) expected VAL={exp}, got rc={r.returncode} out={r.stdout!r}",
                ))
    # R==2-only dispatch (anchors: `use_2launch_fpd ... rows == 2` and
    # `static_assert(R == 2, ...)` in imma_gr_64cta_fused_norm_down_and_up_gate_mean):
    # mode 1 (incl. the "2" compat alias) must never re-open the retired R==4 fused instance.
    dispatch = extract_function(clean, "imma_gr_64cta_fused_norm_down_and_up_gate_mean")
    if dispatch is None or "rows == 2" not in dispatch or "static_assert(R == 2" not in dispatch:
        errs.append((
            "R1_R2ONLY_DISPATCH_MISSING",
            "fused prep+down dispatch must stay rows==2 with static_assert(R == 2)",
        ))
    elif "imma_gr_fused_prep_down_64cta_rN_kernel<4" in dispatch:
        errs.append((
            "R1_R4_DISPATCH_RETIRED_BUT_PRESENT",
            "retired R==4 fused prep+down instance must not be dispatched (SMEM 4724B > 3072B)",
        ))
    return errs


# =============================================================================
# R2: Packed Tik-Tok N=4..16 Multi-Group Contract Static Audit
# =============================================================================

def audit_r2_multigroup_contract(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if fn is None:
        return [("R2_FN_MISSING", "musa_sym_pp_bgen_mtp_packed_tiktok missing in seams.cpp")]

    # 1) N upper bound must be 16 (N < 4 || N > 16), not stale guard `N < 4 || N > 8`.
    has_gt16 = re.search(r"\bN\s*>\s*16\b", fn) is not None
    has_gt8_stale = re.search(r"\bN\s*<\s*4\s*\|\|\s*N\s*>\s*8\b", fn) is not None
    if not has_gt16 or has_gt8_stale:
        errs.append((
            "R2_N_UPPER_BOUND_NOT_16",
            f"packed Tik-Tok must allow N in [4..16] (has N > 16={has_gt16}, stale N > 8={has_gt8_stale})",
        ))

    # 2) max_g > 4 (or Wave X18-B max_g > max_g_cap) hard guard must be retained.
    if not re.search(r"\bmax_g\s*>\s*(?:4|max_g_cap)\b", fn):
        errs.append(("R2_MAX_G_GUARD_MISSING", "packed Tik-Tok must keep `max_g > 4` or `max_g > max_g_cap` guard"))

    # 3) n_groups derivation and max_g computed from n_groups (not hardcoded /2).
    has_n_groups = re.search(r"\bn_groups\b", fn) is not None
    has_n_groups_formula = (
        re.search(r"\bN\s*<=\s*8\b", fn) is not None
        and re.search(r"\(\s*N\s*\+\s*3\s*\)\s*/\s*4|N\s*\+\s*n_groups\s*-\s*1", fn) is not None
    )
    if not (has_n_groups and has_n_groups_formula):
        errs.append((
            "R2_N_GROUPS_MISSING",
            "packed Tik-Tok must compute n_groups = (N <= 8) ? 2 : ((N + 3) / 4)",
        ))
    if re.search(r"\bmax_g\s*=\s*\(\s*N\s*\+\s*1\s*\)\s*/\s*2\s*;", fn) or not re.search(r"\bmax_g\s*=[^;]*\bn_groups\b", fn):
        errs.append((
            "R2_MAX_G_NOT_FROM_N_GROUPS",
            "max_g must be derived from n_groups (not stale `(N + 1) / 2`), keeping max_g <= 4",
        ))

    # 4) Group array must be expanded from grp[2] to grp[4] (or std::array<...,4>).
    has_grp4 = (
        re.search(r"\bgrp\s*\[\s*4\s*\]", fn) is not None
        or re.search(r"std::array\s*<\s*std::vector\s*<\s*int\s*>\s*,\s*4\s*>\s*grp", fn) is not None
    )
    has_grp2_any = re.search(r"\bgrp\s*\[\s*2\s*\]", fn) is not None or re.search(r"\bgrp\s*\[\s*2\s*\]", fn) is not None
    if not has_grp4 or has_grp2_any:
        errs.append((
            "R2_GRP_ARRAY_NOT_4",
            f"packed Tik-Tok must expand group storage to `grp[4]` (has_grp4={has_grp4}, stale grp[2]={has_grp2_any})",
        ))

    # 5) Prime must initialize ALL groups 0..n_groups-1 (not just hardcoded groups 0 and 1).
    prime_loop_ngroups = re.search(
        r"for\s*\([^;]*;\s*[^;]*<\s*n_groups\s*;[^)]*\)[^{;]*\{(?:[^{}]|\{[^{}]*\})*draft_group_and_maybe_launch_nxt",
        fn, re.S,
    ) is not None
    if not prime_loop_ngroups:
        errs.append((
            "R2_PRIME_NOT_ALL_GROUPS",
            "Prime phase must loop over all groups 0..n_groups-1 when drafting initial guesses",
        ))

    # 6) Steady ring advance via modulo n_groups (not hardcoded 2-group toggle swap).
    has_mod_ngroups = re.search(r"%\s*n_groups\b", fn) is not None
    if not has_mod_ngroups:
        errs.append((
            "R2_STEADY_RING_ADVANCE_MISSING",
            "Steady phase must advance through n_groups ring using `% n_groups`",
        ))

    # 7) max_beats must scale with n_groups.
    if not re.search(r"\bburst\s*\*\s*n_groups\b|\bburst\s*\*\s*max_g|n_groups\s*\*\s*burst", fn):
        errs.append((
            "R2_MAX_BEATS_NOT_SCALED",
            "max_beats must scale with n_groups (e.g. burst * n_groups - 1)",
        ))

    # 8) 2-bank ping-pong retained: mb_cur/mb_nxt and strict bank toggle.
    has_mb = re.search(r"\bmb_cur\b", fn) is not None and re.search(r"\bmb_nxt\b", fn) is not None
    has_mb_swap = (
        re.search(r"std::swap\s*\(\s*mb_cur\s*,\s*mb_nxt\s*\)", fn) is not None
        or re.search(r"\bmb_cur\s*\^=\s*1\b", fn) is not None
        or re.search(r"\bmb_cur\s*=\s*1\s*-\s*mb_cur\b", fn) is not None
    )
    if not (has_mb and has_mb_swap):
        errs.append((
            "R2_BANK_PINGPONG_BROKEN",
            "packed Tik-Tok must keep 2-bank ping-pong (`mb_cur`/`mb_nxt` swapped or toggled) to avoid GPU0/GPU1 bank collision",
        ))

    # 9) Exit/drain cleanup: flush_all_hn_offs and final-drain dparity bank-0 rehome for all N slots.
    if not re.search(r"\bflush_all_hn_offs\s*\(\s*\)", fn):
        errs.append(("R2_MISSING_FLUSH_ALL_HN_OFFS", "packed Tik-Tok must call flush_all_hn_offs() before exit/drain"))
    drain_idx = fn.find("wait final drain verification")
    drain_tail = fn[drain_idx:] if drain_idx >= 0 else fn
    if not (
        re.search(r"if\s*\(\s*use_dparity_pp\s*\)", drain_tail) is not None
        and re.search(r"\.\s*parity1\s*=\s*0\b", drain_tail) is not None
        and re.search(r"\.\s*parity0\s*=\s*0\b", drain_tail) is not None
    ):
        errs.append((
            "R2_MISSING_DPARITY_REHOME",
            "packed Tik-Tok final drain must rehome `ps.parity1 = 0` and `ps.parity0 = 0` for all N slots under `if (use_dparity_pp)`",
        ))

    # 10) Per-group slot/wlen arrays must not exceed 4 slots per group.
    if re.search(r"\bprev_wlens\s*\[\s*2\s*\]", fn) or re.search(r"\bPackedStageRows\b[^;]*\bmax_slots\s*=\s*2\b", fn):
        errs.append(("R2_GROUP_SLOT_BOUNDS_REGRESSED", "per-group arrays must stay >=4 slots (grp has up to 4 slots)"))
    if not re.search(r"\bprev_wlens\s*\[\s*(?:4|8)\s*\]", fn):
        errs.append(("R2_PREV_WLENS_NOT_4", "packed Tik-Tok must keep prev_wlens[4] (or prev_wlens[8]) for >=4-slot groups"))

    return errs


# =============================================================================
# R3: Independent C++20 Multi-Group Tik-Tok Behavioral Oracle
# =============================================================================

ORACLE_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

struct SimSlot {
    int pos0 = 0, pos1 = 0;
    int state0 = 100, state1 = 100;
    int parity0 = 0, parity1 = 0;
    int hn_off = 0;
    int wlen = 1;
    int emitted = 0;
    bool stop = false;
    bool alive = true;
    int last_tok = -1;
};

static int next_tok(int pos, int state) { return (pos * 37 + state * 13 + 5) % 251; }
static bool is_eos(int tok) { return tok % 97 == 0; }
static int advance(int state, int tok) { return (state * 31 + tok + 7) % 1000003; }

static std::vector<int> run_single_ref(int slot_idx, int event_mode) {
    int pos = slot_idx % 3;
    int state = 100 + slot_idx * 7;
    int emitted = 0;
    const int max_ctx = (event_mode == 3) ? 5 : 20;
    const int max_new = (event_mode == 2) ? 3 : 8;
    std::vector<int> seq;
    while (emitted < max_new && pos < max_ctx) {
        int t0 = next_tok(pos, state);
        seq.push_back(t0);
        emitted++;
        state = advance(state, t0);
        pos++;
        if (is_eos(t0)) break;
    }
    return seq;
}

static bool run_sim(int N, int event_mode, std::vector<std::vector<int>>& pipe_seq) {
    const int n_groups = (N <= 8) ? 2 : ((N + 3) / 4);
    const int max_g = (N + n_groups - 1) / n_groups;
    if (max_g > 4 || 2 * max_g > 8) return false;

    std::vector<std::vector<int>> grp(n_groups);
    for (int i = 0; i < N; ++i) grp[i % n_groups].push_back(i);
    std::vector<int> seen(N, 0);
    int counted = 0;
    for (int g = 0; g < n_groups; ++g) {
        if (grp[g].empty() || (int)grp[g].size() > 4) return false;
        for (int idx : grp[g]) {
            if (idx < 0 || idx >= N || seen[idx]++) return false;
            counted++;
        }
    }
    if (counted != N) return false;

    const int max_ctx = (event_mode == 3) ? 5 : 20;
    const int max_new = (event_mode == 2) ? 3 : 8;

    std::vector<SimSlot> S(N);
    pipe_seq.assign(N, {});
    for (int i = 0; i < N; ++i) {
        S[i].pos0 = S[i].pos1 = (i % 3);
        S[i].state0 = S[i].state1 = 100 + i * 7;
    }

    // Ring schedule simulation: cur/nxt/mb_cur/mb_nxt with 2-bank ping-pong & fairness.
    int cur = 0, nxt = 1, mb_cur = 0, mb_nxt = 1;
    std::vector<int> last_serviced(n_groups, -1);
    std::vector<int> group_snap_state(N, 0);
    std::vector<int> group_snap_pos(N, 0);

    auto stage0_write = [&](int g, int bank) {
        (void)bank;
        for (int idx : grp[g]) {
            SimSlot& sl = S[idx];
            if (sl.stop || sl.pos1 >= max_ctx) continue;
            sl.wlen = (sl.pos1 + 2 <= max_ctx) ? 2 : 1;
            group_snap_state[idx] = sl.state1;
            group_snap_pos[idx] = sl.pos1;
        }
    };

    auto stage1_verify_and_keep = [&](int g) {
        for (int idx : grp[g]) {
            SimSlot& sl = S[idx];
            if (sl.stop || sl.pos1 >= max_ctx) continue;
            int t0 = next_tok(sl.pos1, sl.state1);
            int st_after0 = advance(sl.state1, t0);
            int kept = 1;
            int t1 = -1;
            if (sl.wlen == 2) {
                t1 = next_tok(sl.pos1 + 1, st_after0);
                bool force_miss = (event_mode == 4) && (idx % 2 == 0);
                if (!is_eos(t0) && !force_miss) kept = 2;
            }
            if (is_eos(t0)) kept = 1;
            int allow = max_new - sl.emitted;
            if (kept > allow) kept = allow;
            if (kept <= 0) { sl.stop = true; continue; }
            if (kept < sl.wlen) {
                sl.parity0 ^= 1;
                sl.parity1 ^= 1;
                sl.state0 = advance(group_snap_state[idx], t0);
                sl.state1 = sl.state0;
            } else {
                int end_state = (sl.wlen == 2) ? advance(st_after0, t1) : st_after0;
                sl.state0 = sl.state1 = end_state;
            }
            pipe_seq[idx].push_back(t0);
            if (kept == 2) pipe_seq[idx].push_back(t1);
            sl.emitted += kept;
            sl.pos0 += kept;
            sl.pos1 += kept;
            sl.hn_off = (sl.emitted % 2 == 0) ? 0 : (sl.emitted % 2);
            if (is_eos(t0) || (kept == 2 && is_eos(t1)) || sl.emitted >= max_new || sl.pos1 >= max_ctx) sl.stop = true;
        }
    };

    // Prime: all groups get initial draft (stage0 bank 0 for grp 0, bank 1 for grp 1, etc.)
    for (int g = 0; g < n_groups; ++g) stage0_write(g, g & 1);

    const int max_beats = 16 * n_groups;
    for (int beat = 0; beat < max_beats; ++beat) {
        int enq = (nxt + 1) % n_groups;
        if (mb_cur == mb_nxt) return false;   // adjacent beat bank collision
        if (enq == nxt) return false;         // ring must advance, not self-loop
        last_serviced[nxt] = beat;

        // GPU1 verifies cur (completed in prior beat), GPU0 stages enq on bank mb_cur (distinct from mb_nxt).
        stage1_verify_and_keep(cur);
        stage0_write(enq, mb_cur);

        cur = nxt;
        nxt = enq;
        std::swap(mb_cur, mb_nxt);

        bool any_alive = false;
        for (int i = 0; i < N; ++i)
            if (!S[i].stop && S[i].pos1 < max_ctx) any_alive = true;
        if (!any_alive) break;
    }

    // Final drain: settle remaining group `nxt` and bank-0 rehome + hn flush.
    stage1_verify_and_keep(nxt);
    for (int i = 0; i < N; ++i) {
        SimSlot& sl = S[i];
        if (sl.parity1 != 0) { sl.parity1 = 0; }
        if (sl.parity0 != 0) { sl.parity0 = 0; }
        sl.hn_off = 0;
    }
    for (int i = 0; i < N; ++i) {
        const SimSlot& sl = S[i];
        if (sl.parity0 != 0 || sl.parity1 != 0 || sl.hn_off != 0) return false;
        if (sl.pos0 != sl.pos1) return false;
        if (sl.state0 != sl.state1) return false;
        auto ref = run_single_ref(i, event_mode);
        if (pipe_seq[i] != ref) return false;
    }
    // Fairness check: every group was serviced at least once.
    for (int g = 0; g < n_groups; ++g)
        if (last_serviced[g] < 0) return false;
    return true;
}

int main() {
    const int Ns[] = {4, 5, 8, 9, 10, 12, 13, 15, 16};
    for (int N : Ns) {
        for (int mode = 0; mode < 5; ++mode) {
            std::vector<std::vector<int>> seq;
            if (!run_sim(N, mode, seq)) {
                std::printf("ORACLE_FAIL N=%d mode=%d\n", N, mode);
                return 1;
            }
        }
    }
    std::printf("ORACLE_OK\n");
    return 0;
}
"""


def audit_r3_behavioral_oracle(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if fn is None:
        return [("R3_FN_MISSING", "musa_sym_pp_bgen_mtp_packed_tiktok missing")]
    # Gate on source contract readiness so oracle is RED before implementation.
    pre = audit_r2_multigroup_contract(seams_src)
    if pre:
        errs.append(("R3_SOURCE_CONTRACT_RED", "; ".join(c for c, _ in pre[:4])))
        return errs

    exe = compile_cached_cpp(ORACLE_CPP, "x15b_r3_oracle")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        errs.append(("R3_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}"))
    return errs


# =============================================================================
# R4: 11 Surgical Single-Fault Mutants
# =============================================================================

def run_11_mutants(repack_src: str, seams_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: revert GR_FUSE_PREP_DOWN unset default from 1 back to 0
    m1 = re.sub(
        r"(if\s*\(\s*[^;\n]*!v\s*\|\|\s*!v\[0\][^;\n]*?\breturn\s+)1(\s*;)",
        r"\g<1>0\g<2>",
        repack_src, count=1,
    )
    if m1 == repack_src:
        # fallback for multi-line default guard
        m1 = re.sub(
            r"(if\s*\([^)]*!v\s*\|\|\s*!v\[0\][^;]*?return\s+)1(\s*;)",
            r"\g<1>0\g<2>",
            repack_src, count=1,
        )
    assert m1 != repack_src, "M01 failed to apply"
    expect_code("M01_FPD_DEFAULT_ZERO", audit_r1_gr_fuse_prep_down(m1), "R1_DEFAULT_MISMATCH")

    # M02: accept invalid HERD_MUSA_GR_FUSE_PREP_DOWN="3" (scoped to imma_musa_gr_fuse_prep_down_mode)
    clean_r = strip_comments(repack_src)
    fn_r = extract_function(clean_r, "imma_musa_gr_fuse_prep_down_mode")
    assert fn_r is not None, "M02 target fn missing"
    fn_r_mut = re.sub(
        r"(v\[0\]\s*==\s*'1'\s*\|\|\s*v\[0\]\s*==\s*'2')",
        r"\1 || v[0] == '3'",
        fn_r, count=1,
    )
    assert fn_r_mut != fn_r, "M02 failed to mutate target fn"
    m2 = clean_r.replace(fn_r, fn_r_mut, 1)
    assert m2 != clean_r, "M02 failed to apply"
    expect_code("M02_FPD_INVALID_ACCEPTED", audit_r1_gr_fuse_prep_down(m2), "R1_INVALID_ACCEPTED")

    # M03: leave N upper bound at 8
    m3 = re.sub(r"\bN\s*>\s*16\b", "N > 8", seams_src, count=1)
    assert m3 != seams_src, "M03 failed to apply"
    expect_code("M03_N_BOUND_STILL_8", audit_r2_multigroup_contract(m3), "R2_N_UPPER_BOUND_NOT_16")

    # M04: drop max_g > 4 / max_g > max_g_cap guard
    m4 = re.sub(r"\bmax_g\s*>\s*(?:4|max_g_cap)\b", "false", seams_src, count=1)
    assert m4 != seams_src, "M04 failed to apply"
    expect_code("M04_MAX_G_GUARD_REMOVED", audit_r2_multigroup_contract(m4), "R2_MAX_G_GUARD_MISSING")

    # M05: grp[4] not expanded (stays grp[2])
    m5 = re.sub(r"\bgrp\s*\[\s*4\s*\]", "grp[2]", seams_src, count=1)
    assert m5 != seams_src, "M05 failed to apply"
    expect_code("M05_GRP_ARRAY_STILL_2", audit_r2_multigroup_contract(m5), "R2_GRP_ARRAY_NOT_4")

    # M06: prime loop only initializes 2 groups instead of 0..n_groups-1
    m6 = re.sub(
        r"(for\s*\([^;]*;\s*[^;]*<\s*)n_groups(\s*;[^)]*\)[^{;]*\{(?:[^{}]|\{[^{}]*\})*draft_group_and_maybe_launch_nxt)",
        r"\g<1>2\g<2>",
        seams_src, count=1, flags=re.S,
    )
    assert m6 != seams_src, "M06 failed to apply"
    expect_code("M06_PRIME_ONLY_2_GROUPS", audit_r2_multigroup_contract(m6), "R2_PRIME_NOT_ALL_GROUPS")

    # M07: steady ring advance still modulo 2 (starves groups 2/3)
    m7 = re.sub(r"%\s*n_groups\b", "% 2", seams_src)
    assert m7 != seams_src, "M07 failed to apply"
    expect_code("M07_STEADY_MOD_2", audit_r2_multigroup_contract(m7), "R2_STEADY_RING_ADVANCE_MISSING")

    # M08: collapse 2-bank ping-pong (no mb swap -> bank collision)
    m8 = re.sub(
        r"std::swap\s*\(\s*mb_cur\s*,\s*mb_nxt\s*\)\s*;",
        "mb_nxt = mb_cur;",
        seams_src, count=1,
    )
    if m8 == seams_src:
        m8 = re.sub(r"\bmb_cur\s*\^=\s*1\b", "/* dropped bank toggle */", seams_src, count=1)
    assert m8 != seams_src, "M08 failed to apply"
    expect_code("M08_BANK_COLLISION", audit_r2_multigroup_contract(m8), "R2_BANK_PINGPONG_BROKEN")

    # M09: omit flush_all_hn_offs() before exit/drain
    m9 = re.sub(r"\bflush_all_hn_offs\s*\(\s*\)\s*;", "/* leaked hn_off */", seams_src)
    assert m9 != seams_src, "M09 failed to apply"
    expect_code("M09_NO_HN_OFF_FLUSH", audit_r2_multigroup_contract(m9), "R2_MISSING_FLUSH_ALL_HN_OFFS")

    # M10: omit final dparity bank-0 rehome block
    clean_s = strip_comments(seams_src)
    fn_s = extract_function(clean_s, "musa_sym_pp_bgen_mtp_packed_tiktok")
    assert fn_s is not None
    rehome_pos = None
    for mm in re.finditer(r"if\s*\(\s*use_dparity_pp\s*\)\s*\{", fn_s):
        rehome_pos = mm
    assert rehome_pos is not None, "M10 rehome block not found"
    lb = fn_s.find("{", rehome_pos.start())
    rb = find_matching(fn_s, lb, "{", "}")
    assert rb > lb, "M10 unmatched brace"
    fn_mut = fn_s[:rehome_pos.start()] + "/* dropped dparity rehome */" + fn_s[rb + 1:]
    m10 = clean_s.replace(fn_s, fn_mut, 1)
    assert m10 != clean_s, "M10 failed to apply"
    expect_code("M10_NO_DPARITY_REHOME", audit_r2_multigroup_contract(m10), "R2_MISSING_DPARITY_REHOME")

    # M11: max_beats not scaled with n_groups
    m11 = re.sub(r"\bburst\s*\*\s*n_groups\b", "burst * 2", seams_src, count=1)
    assert m11 != seams_src, "M11 failed to apply"
    expect_code("M11_MAX_BEATS_NOT_SCALED", audit_r2_multigroup_contract(m11), "R2_MAX_BEATS_NOT_SCALED")

    return fails


class TestWaveX15bB16PackedAndGrFpd2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack = REPACK_HIP.read_text(encoding="utf-8")
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_gr_fuse_prep_down_default1_r2only_failclosed(self) -> None:
        errs = audit_r1_gr_fuse_prep_down(self.repack)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_packed_tiktok_n4_to_16_multigroup_contract(self) -> None:
        errs = audit_r2_multigroup_contract(self.seams)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_multigroup_tiktok_behavioral_oracle(self) -> None:
        errs = audit_r3_behavioral_oracle(self.seams)
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_11_single_fault_mutants(self) -> None:
        pre = (
            audit_r1_gr_fuse_prep_down(self.repack)
            + audit_r2_multigroup_contract(self.seams)
            + audit_r3_behavioral_oracle(self.seams)
        )
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_11_mutants(self.repack, self.seams)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
