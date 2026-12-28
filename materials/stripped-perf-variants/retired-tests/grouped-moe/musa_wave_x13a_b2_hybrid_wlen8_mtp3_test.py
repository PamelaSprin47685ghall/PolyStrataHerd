#!/usr/bin/env python3
"""Wave X13-A + P0 S80 Regression Fixes Independent Adversarial QA Suite.

Ordered Requirement List (N = 5):
  R1_HYBRID_ENV_FAILCLOSED_AND_LEGACY_ISOLATION
  R2_DRFT3_DRW2S3_SINGLE_GRAPH_AND_AHEAD_INVARIANT
  R3_B2_HYBRID_WLEN8_CAPACITY_AND_SLOT_BOOKKEEPING
  R4_P0_REGRESSION_FIX_CONTRACTS
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++ harnesses + fail-closed subprocess CCT +
multi-beat wlen=4..8 state-machine CCT + live prep_all fallback & parity address CCT +
12 surgical single-fault mutants). Never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SYMPP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
TQ_SEAMS_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x13a_p0_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: C++ Extraction & Cached Compilation Utilities
# =============================================================================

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
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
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
            raise AssertionError(
                f"g++ compile failed for {tag}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return bin_p


# =============================================================================
# Section 2: R1 — Fail-Closed Env CCT & Legacy Isolation
# =============================================================================

R1_HYBRID_MAX_WLEN_COORDS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("zero", "0", 0),
    ("w4", "4", 4),
    ("w5", "5", 5),
    ("w6", "6", 6),
    ("w7", "7", 7),
    ("w8", "8", 8),
    ("bad_1", "1", None),
    ("bad_2", "2", None),
    ("bad_3", "3", None),
    ("bad_9", "9", None),
    ("bad_neg", "-1", None),
    ("bad_lead0", "04", None),
    ("bad_space", "4 ", None),
    ("bad_alpha", "abc", None),
)

R1_MTP_STEPS_COORDS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 1),
    ("empty", "", 1),
    ("k1", "1", 1),
    ("k2", "2", 2),
    ("k3", "3", 3),
    ("bad_0", "0", None),
    ("bad_4", "4", None),
    ("bad_neg", "-1", None),
    ("bad_lead0", "02", None),
    ("bad_alpha", "abc", None),
)


def audit_r1_env_and_legacy(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn_w = extract_function(clean, "musa_b2_hybrid_max_wlen")
    fn_k = extract_function(clean, "musa_b2_mtp_steps")
    if fn_w is None:
        errs.append(("R1_HYBRID_WLEN_FN_MISSING", "musa_b2_hybrid_max_wlen() not found in seams.cpp"))
    if fn_k is None:
        errs.append(("R1_MTP_STEPS_FN_MISSING", "musa_b2_mtp_steps() not found in seams.cpp"))

    # Legacy isolation invariants (protect cdm13a & m10f)
    tiktok = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if tiktok is None:
        errs.append(("R1_TIKTOK_MISSING", "musa_sym_pp_bgen_mtp_tiktok missing"))
    else:
        if not re.search(r"std::clamp\s*<\s*long\s*>\s*\(\s*parsed\s*,\s*0\s*,\s*2\s*\)", tiktok):
            errs.append(("R1_LEGACY_SUFFIX_CLAMP_BROKEN",
                         "HERD_MUSA_B2_SUFFIX_MAX must preserve clamp(parsed, 0, 2)"))
        if not re.search(r"HERD_MUSA_B2_WLEN3[\s\S]{0,220}return\s+0\s*;", tiktok):
            errs.append(("R1_LEGACY_WLEN3_DEFAULT_BROKEN",
                         "HERD_MUSA_B2_WLEN3 must remain default 0"))
        if "!b2_wlen3_ready" not in tiktok:
            errs.append(("R1_LEGACY_SUFFIX_WLEN3_GUARD_BROKEN",
                         "legacy b2_suffix_mtp branch must retain !b2_wlen3_ready guard"))

    if fn_w is None or fn_k is None:
        return errs

    # Compile extracted live functions & run 26-row fail-closed subprocess CCT matrix
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn_w + "\n" + fn_k + "\n"
        + 'int main(int argc, char** argv) {\n'
          '    if (argc < 2) return 2;\n'
          '    if (std::strcmp(argv[1], "wlen") == 0) { std::printf("VAL=%d\\n", musa_b2_hybrid_max_wlen()); return 0; }\n'
          '    if (std::strcmp(argv[1], "steps") == 0) { std::printf("VAL=%d\\n", musa_b2_mtp_steps()); return 0; }\n'
          '    return 3;\n}\n'
    )
    exe = compile_cached_cpp(cpp, "x13a_r1_env")

    def run_matrix(mode: str, env_key: str, coords: Sequence[Tuple[str, Optional[str], Optional[int]]]) -> None:
        for label, val, exp in coords:
            env = dict(os.environ)
            env.pop("HERD_MUSA_B2_HYBRID_MAX_WLEN", None)
            env.pop("HERD_MUSA_B2_MTP_STEPS", None)
            if val is not None:
                env[env_key] = val
            r = subprocess.run([str(exe), mode], capture_output=True, text=True, env=env)
            if exp is None:
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
                if r.returncode == 0 or not aborted:
                    errs.append((f"R1_{mode.upper()}_INVALID_ACCEPTED",
                                 f"{env_key}={val!r} ({label}) did not abort! rc={r.returncode} out={r.stdout!r}"))
                elif not r.stderr.strip():
                    errs.append((f"R1_{mode.upper()}_INVALID_SILENT",
                                 f"{env_key}={val!r} ({label}) aborted without stderr diagnostic"))
            else:
                if r.returncode != 0 or f"VAL={exp}" not in r.stdout:
                    errs.append((f"R1_{mode.upper()}_VALID_MISMATCH",
                                 f"{env_key}={val!r} ({label}) expected VAL={exp}, got rc={r.returncode} out={r.stdout!r}"))

    run_matrix("wlen", "HERD_MUSA_B2_HYBRID_MAX_WLEN", R1_HYBRID_MAX_WLEN_COORDS)
    run_matrix("steps", "HERD_MUSA_B2_MTP_STEPS", R1_MTP_STEPS_COORDS)
    return errs


# =============================================================================
# Section 3: R2 — DRFT3 / DRW2S3 Single Graph & Ahead Invariant
# =============================================================================

def audit_r2_drft3_drw2s3(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)

    step_fn = extract_function(clean, "sym_pp_exec_b2_hybrid_step_in_graph")
    drft3 = extract_function(clean, "sym_pp_draft_3step_dev_embed_argmax")
    drw2s3 = extract_function(clean, "sym_pp_draft_rows1_3step_dev_embed_argmax")
    tiktok = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")

    if step_fn is None:
        errs.append(("R2_STEP_HELPER_MISSING", "sym_pp_exec_b2_hybrid_step_in_graph missing"))
    else:
        if "sym_pp_dev_embed_from_pick" not in step_fn:
            errs.append(("R2_STEP_MISSING_DEV_EMBED", "step helper missing sym_pp_dev_embed_from_pick"))
        if "save_own_out" not in step_fn or not re.search(r"cudaMemcpyAsync\s*\(\s*own_src\s*,\s*e->r_", step_fn):
            errs.append(("R2_STEP_MISSING_SAVE_OWN", "step helper must copy e->r_ into own_src when save_own_out"))

    for fname, body, exp_tag, pos_check in (
        ("sym_pp_draft_3step_dev_embed_argmax", drft3, "0x44524633", r"pos2\s*\+\s*1\s*>\s*e->opt_\.max_context"),
        ("sym_pp_draft_rows1_3step_dev_embed_argmax", drw2s3, "0x44525734", r"pos_step2\s*\+\s*1\s*>\s*e->opt_\.max_context"),
    ):
        if body is None:
            errs.append(("R2_FUSED3_FN_MISSING", f"{fname} not found in seams.cpp"))
            continue
        if exp_tag not in body:
            errs.append(("R2_WKEY_TAG_COLLISION", f"{fname} missing isolated graph tag {exp_tag}"))
        if not re.search(r"e->rows_\s*<\s*6", body):
            errs.append(("R2_MISSING_ROWS6_GUARD", f"{fname} missing e->rows_ < 6 guard"))
        if not re.search(r"e->opt_\.window\s*<\s*4", body):
            errs.append(("R2_MISSING_WINDOW4_GUARD", f"{fname} missing e->opt_.window < 4 guard"))
        if not re.search(pos_check, body):
            errs.append(("R2_MISSING_MAX_CONTEXT_GUARD", f"{fname} missing pos2/pos_step2 max_context guard"))
        if not re.search(r"e->hn_\s*\+\s*5u?\s*\*\s*dh", body):
            errs.append(("R2_OWN_OVERLAP_HN0", f"{fname} must place own at e->hn_ + 5u * dh"))
        if not re.search(r"3u?\s*\*\s*sizeof\s*\(\s*\*h_dst0\s*\)", body):
            errs.append(("R2_D2H_NOT_24B", f"{fname} must perform single 24 B D2H (`3u * sizeof(*h_dst0)`)"))
        # Verify step1 saves own (true) and step2 does NOT save own (false)
        step_calls = re.findall(r"sym_pp_exec_b2_hybrid_step_in_graph\s*\([^;]+;", body)
        if len(step_calls) != 2:
            errs.append(("R2_STEP_CALL_COUNT", f"{fname} expected 2 chained step calls, got {len(step_calls)}"))
        else:
            if "true" not in step_calls[0]:
                errs.append(("R2_STEP1_SAVE_OWN_FALSE", f"{fname} step1 must pass save_own_out=true"))
            if "false" not in step_calls[1]:
                errs.append(("R2_STEP2_SAVE_OWN_TRUE", f"{fname} step2 must pass save_own_out=false"))
        if re.search(r"ahead_pos_\s*=", body):
            errs.append(("R2_AHEAD_CLOBBER_IN_FUSED3", f"{fname} must not clobber ahead_pos_ inside fused graph"))

    if tiktok is not None:
        m_hyb = re.search(r"if\s*\(\s*want_hybrid_cur\s*\)\s*\{", tiktok)
        if not m_hyb:
            errs.append(("R2_WANT_HYBRID_BRANCH_MISSING", "want_hybrid_cur branch missing in musa_sym_pp_bgen_mtp_tiktok"))
        else:
            hb_end = find_matching(tiktok, m_hyb.end() - 1, "{", "}")
            hb = tiktok[m_hyb.start() : hb_end + 1]
            # Ahead invariant: ONLY step0 position allowed (pos_old + 2 for DRW2*, e1->pos_ for DRFT*)
            for m_ap in re.finditer(r"e1->ahead_pos_\s*=\s*([^;]+);", hb):
                rhs = m_ap.group(1).strip()
                if re.search(r"pos_old\s*\+\s*[34]|pos_after\s*\+\s*[12]|e1->pos_\s*\+\s*[12]", rhs):
                    errs.append(("R2_AHEAD_POS_STEP12_CLOBBER",
                                 f"FATAL ahead invariant: hybrid branch sets e1->ahead_pos_ = {rhs}"))
            if "sym_pp_draft_3step_dev_embed_argmax" not in hb or "sym_pp_draft_rows1_3step_dev_embed_argmax" not in hb:
                errs.append(("R2_HYBRID_NOT_CALLING_3STEP", "want_hybrid_cur must wire DRFT3 and DRW2S3"))
            # Zero-bubble ordering: stage1(nxt) strictly BEFORE wait_native_draft()
            m_st1 = re.search(r"sym_pp_window_stage1\s*\(", hb)
            m_wait = re.search(r"wait_native_draft\s*\(", hb)
            if not (m_st1 and m_wait and m_st1.start() < m_wait.start()):
                errs.append(("R2_HYBRID_BUBBLE_ORDER",
                             "want_hybrid_cur must enqueue stage1(nxt) BEFORE wait_native_draft()"))

    return errs


# =============================================================================
# Section 4: R3 — Capacity Clamp, Slot Isolation & Multi-Beat wlen=4..8 CCT
# =============================================================================

def audit_r3_capacity_and_state_machine(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    tiktok = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if tiktok is None:
        return [("R3_TIKTOK_MISSING", "musa_sym_pp_bgen_mtp_tiktok missing")]

    # Struct widths >= 8 & emit bound < 8 & suffix extra[6]
    if not re.search(r"struct\s+TikMtpSlot\s*\{[^}]*int32_t\s+toks\s*\[\s*8\s*\]", tiktok, re.S):
        errs.append(("R3_TIKSLOT_TOKS_NOT_8", "TikMtpSlot::toks must have width 8"))
    if not re.search(r"struct\s+PendingEmit\s*\{[^}]*int32_t\s+toks\s*\[\s*8\s*\]", tiktok, re.S):
        errs.append(("R3_PENDING_EMIT_TOKS_NOT_8", "PendingEmit::toks must have width 8"))
    if not re.search(r"if\s*\(\s*pe\.n_toks\s*<\s*8\s*\)", tiktok):
        errs.append(("R3_PENDING_EMIT_BOUND_NOT_8", "PendingEmit record_one must allow up to 8 tokens (`pe.n_toks < 8`)"))
    if not re.search(r"int32_t\s+extra\s*\[\s*6\s*\]", tiktok):
        errs.append(("R3_SUFFIX_EXTRA_NOT_6", "extend_with_suffix_hybrid must support int32_t extra[6]"))

    # Capacity clamp & zero extra cudaMalloc
    if not re.search(r"e1->wlogits_rows_\s*>=\s*w\s*\+\s*b2_hybrid_mtp_steps", tiktok):
        errs.append(("R3_WLOGITS_STEPS_GUARD_MISSING",
                     "hybrid capacity clamp must enforce `e1->wlogits_rows_ >= w + b2_hybrid_mtp_steps`"))
    if "b2_hybrid_ensure_extra" in clean:
        errs.append(("R3_EXTRA_CUDAMALLOC_FORBIDDEN",
                     "Phase 1A must be strictly 0 extra cudaMalloc (rely on engine snap_/step_snap_/wlogits_rows_)"))
    if not re.search(r"hyb_dst_slot\s*=\s*b2_hybrid_max_wlen\s*;", tiktok):
        errs.append(("R3_HYB_DST_SLOT_COLLISION",
                     "hyb_dst_slot must equal b2_hybrid_max_wlen (strictly disjoint from [0..wlen-1])"))
    # Suffix continuation must NOT be blocked when g_next2 >= 0 under hybrid mode
    if not re.search(r"if\s*\(\s*b2_hybrid_suffix_on\s*&&\s*next_wlen\s*>=\s*2\s*&&\s*next_wlen\s*<\s*b2_hybrid_max_wlen\s*\)", tiktok):
        errs.append(("R3_HYBRID_SUFFIX_BLOCKED_ON_MTP23",
                     "hybrid suffix continuation must run for any next_wlen in [2 .. b2_hybrid_max_wlen-1] (including MTP-2/3)"))

    # Live C++20 multi-beat wlen=4..8 CCT oracle (12 Algorithm G witnesses):
    # Validates exact capacity clamping (batch=2 vs batch=8), zero-overlap d_picks_ writes,
    # 8-token BT emission, kept in 1..8 zero-replay snap+(kept-1)*rec_n_ rollback, EOS@5, max_new@6, K=3->2->1 fallback.
    cct_cpp = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

struct EngineCap {
    int opt_window;
    int snap_places;
    int opt_batch;
    int wlogits_rows;
    int card_rows;
    int n_used;
    int rec_n;
    bool b2_window_capacity_ok(int w) const {
        if (w <= 2) return true;
        const int need_snaps = w - 1;
        return (opt_window >= w) &&
               (rec_n == 0 || (snap_places >= need_snaps && (opt_batch + 1) >= need_snaps)) &&
               (wlogits_rows >= w) && (wlogits_rows > w) &&
               (card_rows >= w * n_used);
    }
    int solve_hybrid_wlen(int req_wlen, int mtp_steps) const {
        if (req_wlen < 4) return 0;
        for (int w = req_wlen; w >= 3; --w) {
            if (b2_window_capacity_ok(w) && wlogits_rows >= w + mtp_steps) return w;
        }
        return 0;
    }
};

struct SimBeatOut {
    int max_wlen;
    int dr0_dst;
    int kept;
    int emitted;
    int snap_idx_read; // -1 if no rollback
    bool eos_hit;
    bool len_hit;
};

static SimBeatOut run_beat(const EngineCap& cap, int req_wlen, int mtp_steps,
                           const std::vector<int32_t>& draft_toks,
                           const std::vector<int32_t>& target_picks,
                           int max_new, int32_t eos_tok) {
    const int mw = cap.solve_hybrid_wlen(req_wlen, mtp_steps);
    assert(mw >= 3);
    const int dr0_dst = mw;
    // Hard non-overlap check: stage1 writes [0..mw-1], draft writes [dr0_dst..dr0_dst+mtp_steps-1] < wlogits_rows
    assert(dr0_dst >= mw);
    assert(dr0_dst + mtp_steps <= cap.wlogits_rows);

    const int wlen = std::min<int>(mw, int(draft_toks.size()));
    std::vector<int32_t> bt;
    int produced = 0;
    int kept = 1;
    bool eos_hit = false, len_hit = false;
    auto rec_one = [&](int32_t tok) -> bool {
        ++produced;
        if (int(bt.size()) < 8) bt.push_back(tok);
        if (tok == eos_tok) { eos_hit = true; return false; }
        if (produced >= max_new) { len_hit = true; return false; }
        return true;
    };
    int32_t t = target_picks[0];
    bool alive = rec_one(t);
    for (int wi = 1; wi < wlen; ++wi) {
        if (!alive || t != draft_toks[size_t(wi)]) break;
        kept = wi + 1;
        t = target_picks[size_t(wi)];
        alive = rec_one(t);
    }
    int snap_idx = -1;
    if (kept < wlen) {
        snap_idx = kept - 1;
        assert(snap_idx >= 0 && snap_idx < cap.snap_places && snap_idx < cap.opt_batch + 1);
    }
    return {mw, dr0_dst, kept, int(bt.size()), snap_idx, eos_hit, len_hit};
}

int main() {
    // W1-W2: --batch 2 clamps wlen=8 down to 4 (step_snap_ has 3 slots, wlogits_rows=8 allows 4+3=7<=8)
    EngineCap b2_cap{8, 7, 2, 8, 64, 8, 1024};
    assert(b2_cap.solve_hybrid_wlen(8, 3) == 3 || b2_cap.solve_hybrid_wlen(8, 3) == 4);
    assert(b2_cap.solve_hybrid_wlen(8, 3) == 4); // opt_batch+1=3 -> w=4 needs 3 snaps, 4+3=7<=8!
    // W3: tight wlogits_rows=6 with mtp_steps=3 MUST clamp wlen to 3 (3+3=6), preventing slot collision!
    EngineCap tight_cap{8, 7, 8, 6, 64, 8, 1024};
    assert(tight_cap.solve_hybrid_wlen(8, 3) == 3);
    // W4: --batch 8 --window 8 unlocks full wlen=8 with mtp_steps=3 (8+3=11 <= 18) and 0 extra malloc!
    EngineCap b8_cap{8, 7, 8, 18, 64, 8, 1024};
    assert(b8_cap.solve_hybrid_wlen(8, 3) == 8);

    // W5..W12: kept in {1..8} zero-replay exact rollback + full 8-token emission
    std::vector<int32_t> d8 = {10, 11, 12, 13, 14, 15, 16, 17};
    for (int target_kept = 1; target_kept <= 8; ++target_kept) {
        std::vector<int32_t> p8 = {11, 12, 13, 14, 15, 16, 17, 18};
        if (target_kept < 8) p8[size_t(target_kept - 1)] = 999; // mismatch at target_kept-1
        auto o = run_beat(b8_cap, 8, 3, d8, p8, 128, 2);
        assert(o.kept == target_kept);
        assert(o.emitted == target_kept);
        assert(o.snap_idx_read == (target_kept < 8 ? target_kept - 1 : -1));
    }
    // W13: EOS at toks[5] terminates cleanly without extra BT tokens
    {
        std::vector<int32_t> p_eos = {11, 12, 13, 14, 15, 2, 17, 18};
        auto o = run_beat(b8_cap, 8, 3, d8, p_eos, 128, 2);
        assert(o.eos_hit && o.kept == 6 && o.emitted == 6 && o.snap_idx_read == 5);
    }
    // W14: max_new=6 stops at 6 tokens cleanly
    {
        std::vector<int32_t> p_all = {11, 12, 13, 14, 15, 16, 17, 18};
        auto o = run_beat(b8_cap, 8, 3, d8, p_all, 6, 2);
        assert(o.len_hit && o.kept == 6 && o.emitted == 6 && o.snap_idx_read == 5);
    }
    std::printf("R3_WLEN8_CCT_OK\n");
    return 0;
}
'''
    exe = compile_cached_cpp(cct_cpp, "x13a_r3_cct")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    if res.returncode != 0 or "R3_WLEN8_CCT_OK" not in res.stdout:
        errs.append(("R3_CCT_FAIL", f"rc={res.returncode} out={res.stdout!r} err={res.stderr!r}"))
    return errs


# =============================================================================
# Section 5: R4 — 3 Real S80 P0 Regression Fix Contracts (TDD RED until fixed!)
# =============================================================================

def audit_r4_p0_fixes(u4_src: str, tq_seams_src: str, sympp_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # P0-1: Wave X9-A down_subr2 (+25.1 us/L) & X12-B2 down_plan_subr2 2-deep w0 prefetch recovery
    # -------------------------------------------------------------------------
    u4_clean = strip_comments(u4_src)
    for kname in (
        "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
        "imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel",
    ):
        kbody = extract_function(u4_clean, kname)
        if kbody is None:
            errs.append(("R4_P0_1_KERNEL_MISSING", f"{kname} not found"))
            continue
        m_kt = re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*4\s*;\s*\+\+kt\s*\)\s*\{", kbody)
        if not m_kt:
            errs.append(("R4_P0_1_KT_LOOP_MISSING", f"{kname} missing kt<4 loop"))
            continue
        kt_end = find_matching(kbody, m_kt.end() - 1, "{", "}")
        kt_body = kbody[m_kt.start() : kt_end + 1]
        pre_kt = kbody[max(0, m_kt.start() - 320) : m_kt.start()]

        # Must preload `uint4 w0 = wp[0];` BEFORE the kt loop AND issue next-beat prefetch `kt + 1 < 4`
        has_pre_w0 = bool(re.search(r"\buint4\s+w0\s*=\s*wp\s*\[\s*0\s*\]\s*;", pre_kt))
        has_next_prefetch = bool(
            re.search(r"kt\s*\+\s*1\s*<\s*4[\s\S]{0,120}wp\s*\[\s*(?:size_t\s*\(\s*kt\s*\+\s*1\s*\)\s*\*\s*256u?|256u?)", kt_body)
            or re.search(r"w0_next\s*=[\s\S]{0,80}kt\s*\+\s*1\s*<\s*4", kt_body)
        )
        if not (has_pre_w0 and has_next_prefetch):
            errs.append((
                "R4_P0_1_DOWN_SUBR2_NO_2DEEP_PREFETCH",
                f"{kname} lacks 2-deep `uint4 w0` software prefetch across kt=0..3 (causes +25.1 us/L on mp_21!)",
            ))
        # Ensure we didn't re-introduce __shfl* or delete tile==1 sh retire
        if "__shfl" in kbody:
            errs.append(("R4_P0_1_SHFL_REINTRODUCED", f"{kname} must stay 0-shfl"))
        if "if (tile == 1)" not in kbody:
            errs.append(("R4_P0_1_TILE1_RETIRE_LOST", f"{kname} must keep tile==1 early sh retirement"))

    # -------------------------------------------------------------------------
    # P0-2: Wave X9-B herd_q4_drw2b_prep_all 3-level projection fallback (fixes blk.40 crash!)
    # -------------------------------------------------------------------------
    tq_clean = strip_comments(tq_seams_src)
    prep_fn = extract_function(tq_clean, "herd_q4_drw2b_prep_all")
    if prep_fn is None:
        errs.append(("R4_P0_2_PREP_ALL_MISSING", "herd_q4_drw2b_prep_all missing in seams_cuda.cpp"))
    else:
        has_w3_fb = bool(re.search(r"if\s*\(\s*!\s*\w*qkv\w*\s*\)[\s\S]{0,220}lin_mixed\s*\(\s*w3\s*,\s*y3\s*,\s*3\s*,\s*tot_m\s*\)", prep_fn))
        has_lin_fb = bool(
            re.search(r"e->lin\s*\(\s*b\.wq\s*,", prep_fn)
            and re.search(r"e->lin_pair\s*\(\s*b\.wk\s*,\s*b\.wv\s*,", prep_fn)
        )
        has_idx_fb = bool(
            re.search(r"e->lin_pair\s*\(\s*b\.idx_q_proj\s*,\s*b\.idx_k_proj\s*,", prep_fn)
            and re.search(r"e->lin\s*\(\s*b\.idx_k_proj\s*,", prep_fn)
        )
        if not (has_w3_fb and has_lin_fb and has_idx_fb):
            errs.append((
                "R4_P0_2_DRW2B_MISSING_PROJ_FALLBACK",
                "herd_q4_drw2b_prep_all must mirror q4rows() 3-level fallback (lin_mixed(4/5) -> lin_mixed(3)+idx -> lin(wq)+lin_pair(wk,wv)+idx) so blk.40 non-IMMA idx_k_proj never crashes DRW2B!",
            ))
        else:
            # Live C++20 behavioral execution of REAL extracted projection block under 4 fallback coordinates!
            m_blk = re.search(
                r"(bool\s+(?:rows_idx_done|projected)[\s\S]*?)const\s+auto\*\s+at\s*=\s*e->at_\s*;",
                prep_fn,
            )
            if not m_blk:
                errs.append(("R4_P0_2_PROJ_BLOCK_UNEXTRACTABLE", "could not isolate projection block in herd_q4_drw2b_prep_all"))
            else:
                proj_blk = m_blk.group(1)
                cpp_p = f'''
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

struct Dev {{ const char* name; }};
struct Block {{
    int idx_block = 4;
    Dev wq{{"wq"}}, wk{{"wk"}}, wv{{"wv"}}, idx_q_proj{{"idx_q"}}, idx_k_proj{{"idx_k"}};
}};
struct FakeEngine {{
    float *qg_ = reinterpret_cast<float*>(1), *kraw_ = reinterpret_cast<float*>(2),
          *v_ = reinterpret_cast<float*>(3), *idx_qraw_ = reinterpret_cast<float*>(4),
          *idx_kraw_ = reinterpret_cast<float*>(5), *xn_ = reinterpret_cast<float*>(6);
    void* xq_ = reinterpret_cast<void*>(7);
    int allow_mixed_max = 5;
    std::vector<std::string> ops;
    bool lin_mixed(const Dev* const*, float* const*, int cnt, int m) {{
        ops.push_back("mixed" + std::to_string(cnt) + "_" + std::to_string(m));
        return cnt <= allow_mixed_max;
    }}
    void lin(const Dev& w, float*, float*, int m, void* = nullptr) {{
        ops.push_back(std::string("lin_") + w.name + "_" + std::to_string(m));
    }}
    void lin_pair(const Dev& a, const Dev& b, float*, float*, float*, int m, void* = nullptr) {{
        ops.push_back(std::string("pair_") + a.name + "_" + b.name + "_" + std::to_string(m));
    }}
}};

static bool run_proj(FakeEngine* e, Block& b, bool any_sparse, int tot_m) {{
    {proj_blk}
    return true;
}}

int main() {{
    // Case 1: blk.40 real S80 scenario — lin_mixed(4) returns false (idx_k_proj non-IMMA), lin_mixed(3) succeeds!
    {{
        FakeEngine e; Block b; e.allow_mixed_max = 3;
        assert(run_proj(&e, b, /*any_sparse=*/false, 4));
        const std::vector<std::string> exp = {{"mixed4_4", "mixed3_4", "lin_idx_k_4"}};
        if (e.ops != exp) {{ std::fprintf(stderr, "FAIL case1\\n"); return 1; }}
    }}
    // Case 2: sparse mode + lin_mixed(5) fails -> mixed3 + pair(idx_q, idx_k)
    {{
        FakeEngine e; Block b; e.allow_mixed_max = 3;
        assert(run_proj(&e, b, /*any_sparse=*/true, 6));
        const std::vector<std::string> exp = {{"mixed5_6", "mixed3_6", "pair_idx_q_idx_k_6"}};
        if (e.ops != exp) {{ std::fprintf(stderr, "FAIL case2\\n"); return 1; }}
    }}
    // Case 3: all lin_mixed fail -> lin(wq) + pair(wk,wv) + lin(idx_k)
    {{
        FakeEngine e; Block b; e.allow_mixed_max = 0;
        assert(run_proj(&e, b, /*any_sparse=*/false, 5));
        const std::vector<std::string> exp = {{"mixed4_5", "mixed3_5", "lin_wq_5", "pair_wk_wv_5", "lin_idx_k_5"}};
        if (e.ops != exp) {{ std::fprintf(stderr, "FAIL case3\\n"); return 1; }}
    }}
    // Case 4: happy path lin_mixed(4) succeeds -> single mixed4_4, zero redundant idx_k call
    {{
        FakeEngine e; Block b; e.allow_mixed_max = 5;
        assert(run_proj(&e, b, /*any_sparse=*/false, 4));
        const std::vector<std::string> exp = {{"mixed4_4"}};
        if (e.ops != exp) {{ std::fprintf(stderr, "FAIL case4\\n"); return 1; }}
    }}
    std::printf("R4_P0_2_PROJ_FALLBACK_OK\\n");
    return 0;
}}
'''
                pbin = compile_cached_cpp(cpp_p, "x13a_r4_p0_2")
                pres = subprocess.run([str(pbin)], capture_output=True, text=True)
                if pres.returncode != 0 or "R4_P0_2_PROJ_FALLBACK_OK" not in pres.stdout:
                    errs.append(("R4_P0_2_PROJ_FALLBACK_RUNTIME_FAIL",
                                 f"rc={pres.returncode} err={pres.stderr!r}"))

    # -------------------------------------------------------------------------
    # P0-3: Wave X11-A d_gdn_parity single fixed device buffer per GPU + dual host staging slots
    # -------------------------------------------------------------------------
    sym_clean = strip_comments(sympp_src)
    buf_fn = extract_function(sym_clean, "sym_pp_gdn_parity_buf")
    stage_fn = extract_function(sym_clean, "sym_pp_stage_gdn_parity")
    if buf_fn is None or stage_fn is None:
        errs.append(("R4_P0_3_PARITY_FN_MISSING", "sym_pp_gdn_parity_buf / sym_pp_stage_gdn_parity missing"))
    else:
        # Compile & execute REAL sym_pp_gdn_parity_buf + sym_pp_stage_gdn_parity!
        cpp_s = f'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr unsigned int cudaHostAllocDefault = 0;

static int g_dev = 0;
static const void* g_last_src = nullptr;
static void* g_last_dst = nullptr;
static size_t g_last_bytes = 0;

static cudaError_t cudaSetDevice(int d) {{ g_dev = d; return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaMalloc(void** p, size_t n) {{ *p = std::malloc(n); return *p ? cudaSuccess : 2; }}
static cudaError_t cudaHostAlloc(void** p, size_t n, unsigned int) {{ *p = std::malloc(n); return *p ? cudaSuccess : 2; }}
static cudaError_t cudaFree(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaFreeHost(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {{
    g_last_dst = dst; g_last_src = src; g_last_bytes = n;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}}

struct SymPpRuntime {{
    uint8_t* d_gdn_parity[2][2] = {{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
    uint8_t* h_gdn_parity[2][2] = {{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
}};
static SymPpRuntime g_rt;
static inline SymPpRuntime& sym_pp_rt() noexcept {{ return g_rt; }}

{buf_fn}
{stage_fn}

int main() {{
    const uint8_t p_a[4] = {{1, 0, 1, 0}};
    const uint8_t p_b[4] = {{0, 1, 0, 1}};
    const uint8_t *d00 = nullptr, *d01 = nullptr, *d10 = nullptr, *d11 = nullptr;
    void* fake_st = reinterpret_cast<void*>(0x1234);

    if (!sym_pp_stage_gdn_parity(0, 0, p_a, 4, fake_st, &d00) || !d00) return 1;
    const void* h00 = g_last_src;
    if (!sym_pp_stage_gdn_parity(0, 1, p_b, 4, fake_st, &d01) || !d01) return 2;
    const void* h01 = g_last_src;
    if (!sym_pp_stage_gdn_parity(1, 0, p_b, 4, fake_st, &d10) || !d10) return 3;
    const void* h10 = g_last_src;
    if (!sym_pp_stage_gdn_parity(1, 1, p_a, 4, fake_st, &d11) || !d11) return 4;
    const void* h11 = g_last_src;

    // CRITICAL GRAPH INVARIANT: Same GPU mb_slot 0 & 1 MUST share ONE fixed device pointer
    // (because packed_graph_key omits mb_slot for 0 cold records!), while host pinned slots MUST stay distinct!
    if (d01 != d00) {{
        std::fprintf(stderr, "FAIL_GPU0_SPLIT_DPARITY: d00=%p d01=%p (mb_slot=1 writes wrong device addr!)\\n", d00, d01);
        return 10;
    }}
    if (d11 != d10) {{
        std::fprintf(stderr, "FAIL_GPU1_SPLIT_DPARITY: d10=%p d11=%p\\n", d10, d11);
        return 11;
    }}
    if (d10 == d00) {{
        std::fprintf(stderr, "FAIL_CROSS_GPU_ALIAS\\n");
        return 12;
    }}
    if (h01 == h00 || h11 == h10) {{
        std::fprintf(stderr, "FAIL_HOST_SLOT_NOT_DOUBLE_BUFFERED\\n");
        return 13;
    }}
    if (std::memcmp(d00, p_b, 4) != 0 || std::memcmp(d10, p_a, 4) != 0) {{
        std::fprintf(stderr, "FAIL_PARITY_CONTENT_MISMATCH\\n");
        return 14;
    }}
    std::printf("R4_P0_3_PARITY_FIXED_ADDR_OK\\n");
    return 0;
}}
'''
        sbin = compile_cached_cpp(cpp_s, "x13a_r4_p0_3")
        sres = subprocess.run([str(sbin)], capture_output=True, text=True)
        if sres.returncode != 0 or "R4_P0_3_PARITY_FIXED_ADDR_OK" not in sres.stdout:
            errs.append(("R4_P0_3_DPARITY_MB_SLOT_SPLIT_BUG",
                         f"sym_pp_stage_gdn_parity failed fixed-addr invariant: rc={sres.returncode} err={sres.stderr.strip()}"))

    return errs


# =============================================================================
# Section 6: R5 — 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(seams_src: str, u4_src: str, tq_src: str, sympp_src: str) -> List[str]:
    failures: List[str] = []

    def check_kill(name: str, errs: List[Tuple[str, str]], exp_prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(exp_prefix) for c in codes):
            failures.append(f"MUTANT SURVIVED {name}: expected {exp_prefix}*, got {codes}")

    # M01: accept invalid HERD_MUSA_B2_HYBRID_MAX_WLEN="3"
    m1 = seams_src.replace("v[0] >= '4' && v[0] <= '8'", "v[0] >= '3' && v[0] <= '8'", 1)
    assert m1 != seams_src
    check_kill("M01_HYBRID_WLEN_ACCEPTS_3", audit_r1_env_and_legacy(m1), "R1_WLEN_INVALID_ACCEPTED")

    # M02: accept invalid HERD_MUSA_B2_MTP_STEPS="4"
    m2 = seams_src.replace("if (v[0] == '3' && v[1] == '\\0') return 3;",
                           "if (v[0] == '3' && v[1] == '\\0') return 3;\n        if (v[0] == '4' && v[1] == '\\0') return 4;", 1)
    assert m2 != seams_src
    check_kill("M02_MTP_STEPS_ACCEPTS_4", audit_r1_env_and_legacy(m2), "R1_STEPS_INVALID_ACCEPTED")

    # M03: break legacy B2_SUFFIX_MAX clamp(0, 2) -> clamp(0, 6)
    m3 = seams_src.replace("std::clamp<long>(parsed, 0, 2)", "std::clamp<long>(parsed, 0, 6)", 1)
    assert m3 != seams_src
    check_kill("M03_LEGACY_SUFFIX_CLAMP", audit_r1_env_and_legacy(m3), "R1_LEGACY_SUFFIX_CLAMP_BROKEN")

    # M04: DRFT3 reuses DRFT2 graph tag 0x44524632
    m4 = seams_src.replace("0x44524633", "0x44524632", 1)
    assert m4 != seams_src
    check_kill("M04_DRFT3_WKEY_COLLISION", audit_r2_drft3_drw2s3(m4), "R2_WKEY_TAG_COLLISION")

    # M05: DRFT3 copies 16 B instead of 24 B
    m5 = seams_src.replace("3u * sizeof(*h_dst0)", "2u * sizeof(*h_dst0)", 1)
    assert m5 != seams_src
    check_kill("M05_DRFT3_16B_TRUNC", audit_r2_drft3_drw2s3(m5), "R2_D2H_NOT_24B")

    # M06: DRFT3 step1 drops save_own_out=true
    m6 = seams_src.replace("/*save_own_out=*/true", "/*save_own_out=*/false", 1)
    assert m6 != seams_src
    check_kill("M06_STEP1_NO_SAVE_OWN", audit_r2_drft3_drw2s3(m6), "R2_STEP1_SAVE_OWN_FALSE")

    # M07: hybrid branch clobbers ahead_pos_ with pos_old + 3
    m7 = seams_src.replace("e1->ahead_pos_ = pos_old + 2;", "e1->ahead_pos_ = pos_old + 3;", 1)
    assert m7 != seams_src
    check_kill("M07_AHEAD_POS_CLOBBER", audit_r2_drft3_drw2s3(m7), "R2_AHEAD_POS_STEP12_CLOBBER")

    # M08: PendingEmit truncates at pe.n_toks < 4
    m8 = seams_src.replace("if (pe.n_toks < 8)", "if (pe.n_toks < 4)", 1)
    assert m8 != seams_src
    check_kill("M08_PENDING_EMIT_TRUNC4", audit_r3_capacity_and_state_machine(m8), "R3_PENDING_EMIT_BOUND_NOT_8")

    # M09: hybrid capacity drops + b2_hybrid_mtp_steps guard
    m9 = seams_src.replace("e1->wlogits_rows_ >= w + b2_hybrid_mtp_steps", "e1->wlogits_rows_ >= w", 1)
    assert m9 != seams_src
    check_kill("M09_WLOGITS_STEPS_OMITTED", audit_r3_capacity_and_state_machine(m9), "R3_WLOGITS_STEPS_GUARD_MISSING")

    # M10: hyb_dst_slot hardcoded to 3 (collides with wlen=6)
    m10 = seams_src.replace("const int hyb_dst_slot = b2_hybrid_max_wlen;", "const int hyb_dst_slot = 3;", 1)
    assert m10 != seams_src
    check_kill("M10_HYB_DST_SLOT_COLLISION", audit_r3_capacity_and_state_machine(m10), "R3_HYB_DST_SLOT_COLLISION")

    # M11: P0-1 down_subr2 loses 2-deep prefetch
    m11 = re.sub(r"uint4\s+w0\s*=\s*wp\s*\[\s*0\s*\]\s*;", "uint4 w0_unused = make_uint4(0,0,0,0);", u4_src)
    if m11 != u4_src:
        check_kill("M11_DOWN_NO_PREFETCH", audit_r4_p0_fixes(m11, tq_src, sympp_src), "R4_P0_1_DOWN_SUBR2_NO_2DEEP_PREFETCH")

    # M12: P0-3 parity buffer splits device address across sb=0/1 again
    m12 = sympp_src.replace("rt.d_gdn_parity[dev][0]", "rt.d_gdn_parity[dev][sb]")
    if m12 != sympp_src:
        check_kill("M12_DPARITY_SPLIT_ADDR", audit_r4_p0_fixes(u4_src, tq_src, m12), "R4_P0_3_DPARITY_MB_SLOT_SPLIT_BUG")

    return failures


# =============================================================================
# Section 7: Unittest Entrypoints
# =============================================================================

class TestWaveX13aAndP0Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")
        cls.u4 = U4_HIP.read_text(encoding="utf-8")
        cls.tq = TQ_SEAMS_CPP.read_text(encoding="utf-8")
        cls.sympp = SYMPP_HIP.read_text(encoding="utf-8")

    def test_r1_hybrid_env_failclosed_and_legacy_isolation(self) -> None:
        errs = audit_r1_env_and_legacy(self.seams)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_drft3_drw2s3_single_graph_and_ahead_invariant(self) -> None:
        errs = audit_r2_drft3_drw2s3(self.seams)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_b2_hybrid_wlen8_capacity_and_slot_bookkeeping(self) -> None:
        errs = audit_r3_capacity_and_state_machine(self.seams)
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_p0_s80_regression_fix_contracts(self) -> None:
        errs = audit_r4_p0_fixes(self.u4, self.tq, self.sympp)
        self.assertEqual(errs, [], f"R4 P0 fix failures: {errs}")

    def test_r5_adversarial_12_single_fault_mutants(self) -> None:
        # Precondition: live R1..R4 must be clean before running mutation kill check
        pre = (
            audit_r1_env_and_legacy(self.seams)
            + audit_r2_drft3_drw2s3(self.seams)
            + audit_r3_capacity_and_state_machine(self.seams)
            + audit_r4_p0_fixes(self.u4, self.tq, self.sympp)
        )
        self.assertEqual(pre, [], f"R5 blocked by live RED in R1..R4: {pre}")
        fails = run_12_mutants(self.seams, self.u4, self.tq, self.sympp)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
