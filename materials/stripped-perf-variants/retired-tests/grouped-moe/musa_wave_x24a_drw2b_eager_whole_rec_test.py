#!/usr/bin/env python3
"""Wave X24-A Independent Adversarial TDD Suite (pure CPU, no source edits, no remote GPU).

Contract under test:
  `musa_drw2b_eager_whole_rec_enabled()` (fail-closed env HERD_MUSA_DRW2B_EAGER_WHOLE_REC)
  and `sym_pp_draft_rows_and_batch_fused_argmax()` must keep `whole_rec_ = true` during the
  eager draft body (default ON) while preserving the pre-X24 `recording_` fallback when OFF.

Requirement slices:
  R1: Static contract audit over live features/grouped-moe/src/seams.cpp.
  R2: 10-point fail-closed CCT on live `musa_drw2b_eager_whole_rec_enabled()`.
  R3: C++20 UBSan 16-combo (x prev_whole_rec 2) end-to-end behavior + exception-safety oracle.
  R4: 15 single-fault mutants over canonical fixture killed by exact rule IDs.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x24a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Source helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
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


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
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


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1, src[start : rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


# ---------------------------------------------------------------------------
# R1: static contract audit
# ---------------------------------------------------------------------------

def audit_static(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    seams = strip_comments(src)

    env_fn = extract_function(seams, "musa_drw2b_eager_whole_rec_enabled")
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", "seams.cpp missing musa_drw2b_eager_whole_rec_enabled"))
    else:
        if not re.search(r"getenv\s*\(\s*\"HERD_MUSA_DRW2B_EAGER_WHOLE_REC\"\s*\)", env_fn):
            errs.append(("R1_ENV_VAR_MISSING", "env fn must read HERD_MUSA_DRW2B_EAGER_WHOLE_REC"))
        if not re.search(r"!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'[^;]*return\s+true", env_fn, re.S):
            errs.append(("R1_ENV_DEFAULT_BAD", "unset/empty must default true"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'[^;]*return\s+true", env_fn, re.S):
            errs.append(("R1_ENV_ACCEPT_1_BAD", "value '1' must return true"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'[^;]*return\s+false", env_fn, re.S):
            errs.append(("R1_ENV_ACCEPT_0_BAD", "value '0' must return false"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn):
            errs.append(("R1_ENV_INVALID_NO_ABORT", "invalid env value must abort()"))
        if not re.search(r"\b(?:std::)?fprintf\s*\(\s*stderr", env_fn):
            errs.append(("R1_ENV_INVALID_NO_STDERR", "invalid env value must emit stderr diagnostic"))

    fn = extract_function(seams, "sym_pp_draft_rows_and_batch_fused_argmax")
    if fn is None:
        errs.append(("R1_DRAFT_FN_MISSING", "seams.cpp missing sym_pp_draft_rows_and_batch_fused_argmax"))
        return errs

    if not re.search(r"sym_pp_exec_graph\s*\(\s*e\s*,\s*wkey\s*,\s*allow_graph\s*,\s*\[&\s*\]", fn):
        errs.append(("R1_EXEC_GRAPH_CALL_MISSING", "sym_pp_exec_graph(e, wkey, allow_graph, [&]) call missing"))

    m_wrg = re.search(
        r"struct\s+WholeRecGuard\s*\{.*?\}\s*wrg\s*\{\s*e->whole_rec_\s*,\s*e->whole_rec_\s*\}\s*;",
        fn, re.S,
    )
    if not m_wrg:
        errs.append(("R1_WHOLE_REC_GUARD_MISSING", "WholeRecGuard wrg{e->whole_rec_, e->whole_rec_}; missing"))

    if not re.search(r"\bDeferMoeCombineGuard\s+dmcg\s*\{\s*\}\s*;", fn):
        errs.append(("R1_DEFER_GUARD_MISSING", "DeferMoeCombineGuard dmcg{}; missing"))

    m_assign = re.search(
        r"e->whole_rec_\s*=\s*musa_drw2b_eager_whole_rec_enabled\s*\(\s*\)\s*\?\s*true\s*:\s*e->recording_\s*;",
        fn,
    )
    if not m_assign:
        errs.append(("R1_WHOLE_REC_ASSIGN_NOT_GATED",
                     "e->whole_rec_ must be assigned via musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_"))
    if re.search(r"e->whole_rec_\s*=\s*e->recording_\s*;", fn):
        errs.append(("R1_OLD_WHOLE_REC_ASSIGN_PRESENT", "legacy e->whole_rec_ = e->recording_; still present"))

    def first_pos(pat: str) -> int:
        mm = re.search(pat, fn)
        return mm.start() if mm else -1

    pos_sym = first_pos(r"sym_pp_exec_graph\s*\(")
    pos_wrg = m_wrg.start() if m_wrg else -1
    pos_assign = m_assign.start() if m_assign else -1
    pos_dmcg = first_pos(r"DeferMoeCombineGuard\s+dmcg\s*\{\s*\}\s*;")
    pos_rows = first_pos(r"e->rows_of_\s*=\s*nullptr\s*;")
    pos_nrows = first_pos(r"e->n_rows_of_\s*=\s*0\s*;")
    pos_router = first_pos(r"e->moe_router\s*\(")
    pos_shared = first_pos(r"e->moe_shared\s*\(")
    pos_card = first_pos(r"e->moe_card\s*\(")
    pos_tail = first_pos(r"e->layer_tail\s*\(")
    pos_allow_true = first_pos(r"g_allow_defer_moe_combine\s*=\s*defer_head\s*;")
    pos_gr_read = first_pos(r"e->gr_read\s*\(\s*e->d_hc_head_")
    if pos_router < 0:
        errs.append(("R1_MOE_ROUTER_MISSING", "e->moe_router call missing"))
    if pos_shared < 0:
        errs.append(("R1_MOE_SHARED_MISSING", "e->moe_shared call missing"))
    if pos_card < 0:
        errs.append(("R1_MOE_CARD_MISSING", "e->moe_card call missing"))
    if pos_tail < 0:
        errs.append(("R1_LAYER_TAIL_MISSING", "e->layer_tail call missing"))
    if pos_allow_true < 0:
        errs.append(("R1_ALLOW_DEFER_SET_MISSING", "g_allow_defer_moe_combine = defer_head; missing"))
    if pos_gr_read < 0:
        errs.append(("R1_GR_READ_DHC_HEAD_MISSING", "e->gr_read(e->d_hc_head_, ...) missing"))

    if pos_rows < 0:
        errs.append(("R1_ROWS_OF_CLEAR_MISSING", "e->rows_of_ = nullptr; missing"))
    if pos_nrows < 0:
        errs.append(("R1_N_ROWS_OF_CLEAR_MISSING", "e->n_rows_of_ = 0; missing"))

    if pos_wrg >= 0 and pos_assign >= 0 and not (pos_wrg < pos_assign):
        errs.append(("R1_WHOLE_REC_ASSIGN_ORDER_BAD", "whole_rec_ assignment must follow WholeRecGuard"))
    if pos_assign >= 0 and pos_router >= 0 and not (pos_assign < pos_router):
        errs.append(("R1_WHOLE_REC_ASSIGN_BEFORE_ROUTER_BAD", "whole_rec_ assignment must precede moe_router"))
    if pos_assign >= 0 and pos_dmcg >= 0 and not (pos_dmcg < pos_router):
        errs.append(("R1_DEFER_GUARD_ORDER_BAD", "DeferMoeCombineGuard must precede moe_router"))
    if pos_rows >= 0 and pos_router >= 0 and not (pos_rows < pos_router):
        errs.append(("R1_ROWS_OF_CLEAR_AFTER_ROUTER_BAD", "rows_of_ = nullptr must precede moe_router"))
    if pos_shared >= 0 and pos_allow_true >= 0 and pos_card >= 0:
        if not (pos_shared < pos_allow_true < pos_card):
            errs.append(("R1_ALLOW_DEFER_ORDER_BAD", "defer_head assignment must sit between moe_shared and moe_card"))
    if pos_card >= 0 and pos_tail >= 0 and pos_allow_true >= 0:
        if not (pos_allow_true < pos_card < pos_tail):
            errs.append(("R1_CARD_TAIL_ORDER_BAD", "expected defer_head < moe_card < layer_tail"))
    if pos_tail >= 0 and pos_gr_read >= 0:
        m_after_tail = re.search(r"g_allow_defer_moe_combine\s*=\s*false\s*;", fn[pos_tail:])
        if not m_after_tail or not (pos_tail + m_after_tail.start() < pos_gr_read):
            errs.append(("R1_ALLOW_DEFER_RESET_ORDER_BAD",
                         "g_allow_defer_moe_combine = false must appear after layer_tail and before gr_read(d_hc_head_)"))
    if pos_gr_read >= 0:
        if not re.search(r"flush_pending_moe_combine\s*\(\s*\)\s*;", fn[pos_gr_read:]):
            errs.append(("R1_FINAL_FLUSH_MISSING", "final flush_pending_moe_combine() after gr_read(d_hc_head_) missing"))

    return errs


# ---------------------------------------------------------------------------
# R2: fail-closed CCT on live env function
# ---------------------------------------------------------------------------

def compile_env_probe(env_fn_src: str) -> pathlib.Path:
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + env_fn_src
        + "\nint main() { std::printf(\"RES=%d\\n\", musa_drw2b_eager_whole_rec_enabled() ? 1 : 0); return 0; }\n"
    )
    tag = "x24a_env_probe"
    h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    exe = CACHE_DIR / f"{tag}_{h}"
    if exe.exists():
        return exe
    src = exe.with_suffix(".cpp")
    src.write_text(code)
    r = subprocess.run(
        ["g++", "-std=c++20", "-O0", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
         str(src), "-o", str(exe)],
        capture_output=True, text=True, timeout=60,
    )
    if r.returncode != 0:
        raise RuntimeError(f"env probe compile failed: {r.stderr[:800]}")
    return exe


# ---------------------------------------------------------------------------
# R3: C++20 UBSan model oracle
# ---------------------------------------------------------------------------

R3_CPP = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

struct Counters {
    int router_scores = 0;
    int orig_router = 0;
    int pcie_copy2 = 0;
    int shared_append = 0;
    int shared_standalone = 0;
    int moe_sum_standalone = 0;
    int moe_defer = 0;
    int gr_write_standalone = 0;
    int gr_write_deferred = 0;
    int flush_consumed = 0;
    int head_gr = 0;
};

struct E {
    bool whole_rec_ = false;
    bool recording_ = false;
    bool opt_graphs = true;
    bool opt_dump = false;
    bool all_cached = true;
    bool bell = false;
    bool card_far = false;
    bool block_pass_ = false;
    bool df2_ = false;
    int n_ff_shexp_ = 512;
    int n_used_ = 8;
    int card_rows_ = 1024;
    const int* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    bool moe_left_ = false;
};

static bool g_allow_defer_moe_combine = false;
static bool g_allow_defer_mulsig = false;
static bool g_pending_valid = false;

static void flush_pending_moe_combine(Counters* c) {
    if (!g_pending_valid) return;
    g_pending_valid = false;
    if (c) c->flush_consumed++;
}

struct DeferMoeCombineGuard {
    bool prev_allow;
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept
        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_moe_combine = false;
        g_allow_defer_mulsig = true;
    }
    ~DeferMoeCombineGuard() {
        flush_pending_moe_combine(nullptr);
        g_allow_defer_moe_combine = prev_allow;
        g_allow_defer_mulsig = prev_mulsig;
    }
};

static bool musa_moe_router(E& e, Counters& c) {
    if (e.whole_rec_ && e.all_cached && !e.opt_dump) {
        c.router_scores++;
        return true;
    }
    c.orig_router++;
    c.pcie_copy2++;
    return false;
}

static bool q4_moe_sum_later(const E& e, int n) {
    return e.whole_rec_ && !e.bell && !e.rows_of_ && !e.opt_dump &&
           e.all_cached && !e.card_far && !e.block_pass_ &&
           n >= 1 && n <= 16 && (n * e.n_used_ <= e.card_rows_) &&
           e.n_ff_shexp_ == 512;
}

static void shared_impl(E& e, int rows, Counters& c) {
    const bool defer_sum = q4_moe_sum_later(e, rows);
    const bool can_append_sh = defer_sum && e.n_ff_shexp_ == 512 &&
                               rows >= 1 && rows <= 31 && !e.bell && !e.card_far &&
                               !e.opt_dump && rows * e.n_used_ <= e.card_rows_;
    if (can_append_sh) c.shared_append++;
    else c.shared_standalone++;
}

static bool moe_card(E& e, int rows, Counters& c) {
    if (q4_moe_sum_later(e, rows)) {
        e.moe_left_ = true;
        c.moe_defer++;
        return true;
    }
    c.moe_sum_standalone++;
    return false;
}

static void layer_tail(E& e, Counters& c) {
    if (std::exchange(e.moe_left_, false)) {
        if (g_allow_defer_moe_combine && !e.bell && !e.card_far && !e.opt_dump) {
            g_pending_valid = true;
            c.gr_write_deferred++;
        } else {
            c.gr_write_standalone++;
        }
    } else {
        c.gr_write_standalone++;
    }
}

static void gr_read_d_hc_head(E& e, Counters& c) {
    (void)e;
    c.head_gr++;
    if (g_pending_valid) {
        g_pending_valid = false;
        c.flush_consumed++;
    }
}

// Mirrors sym_pp_draft_rows_and_batch_fused_argmax with the X24-A whole_rec_ gate.
static void run_body(E& e, bool allow_graph, bool env_on, bool df2, bool throw_in_body, Counters& c) {
    struct WholeRecGuard {
        bool& on;
        bool prev;
        ~WholeRecGuard() { on = prev; }
    } wrg{e.whole_rec_, e.whole_rec_};
    DeferMoeCombineGuard dmcg{};
    flush_pending_moe_combine(&c);
    g_allow_defer_moe_combine = false;
    e.rows_of_ = nullptr;
    e.n_rows_of_ = 0;
    e.moe_left_ = false;
    e.recording_ = allow_graph; // capture sets recording_=true; eager path false
    e.whole_rec_ = env_on ? true : e.recording_;
    const bool defer_head = (!df2 && !e.opt_dump);
    musa_moe_router(e, c);
    shared_impl(e, 8, c);
    g_allow_defer_moe_combine = defer_head;
    moe_card(e, 8, c);
    layer_tail(e, c);
    if (throw_in_body) throw std::runtime_error("boom");
    g_allow_defer_moe_combine = false;
    gr_read_d_hc_head(e, c);
    flush_pending_moe_combine(&c);
}

static void broken_no_guard(E& e, bool env_on, bool df2, Counters& c) {
    const bool prev = e.whole_rec_;
    (void)prev;
    e.whole_rec_ = env_on ? true : e.recording_;
    const bool defer_head = !df2;
    musa_moe_router(e, c);
    shared_impl(e, 8, c);
    g_allow_defer_moe_combine = defer_head;
    moe_card(e, 8, c);
    layer_tail(e, c);
    g_allow_defer_moe_combine = false;
    gr_read_d_hc_head(e, c);
    flush_pending_moe_combine(&c);
    // Deliberately never restores e.whole_rec_ or g_allow.
}

static bool verify_case(bool allow_graph, bool env_on, bool df2, bool thr, bool prev_whole_rec) {
    E e;
    e.whole_rec_ = prev_whole_rec;
    e.recording_ = false;
    e.df2_ = df2;
    Counters c;
    g_allow_defer_moe_combine = false;
    g_pending_valid = false;
    bool threw = false;
    try {
        run_body(e, allow_graph, env_on, df2, thr, c);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    const bool expect_whole_rec_active = env_on || allow_graph;
    if (!threw && !thr) {
        if (env_on && !allow_graph) {
            if (c.router_scores != 1 || c.pcie_copy2 != 0) return false;
            if (c.shared_append != 1 || c.shared_standalone != 0) return false;
            if (c.moe_defer != 1 || c.moe_sum_standalone != 0) return false;
            if (!df2) {
                if (c.gr_write_deferred != 1 || c.gr_write_standalone != 0 || c.flush_consumed != 1) return false;
            } else {
                if (c.gr_write_deferred != 0 || c.gr_write_standalone != 1) return false;
            }
        } else if (!expect_whole_rec_active) {
            if (c.orig_router != 1 || c.pcie_copy2 != 1) return false;
            if (c.shared_standalone != 1 || c.shared_append != 0) return false;
            if (c.moe_sum_standalone != 1 || c.moe_defer != 0) return false;
            if (c.gr_write_standalone != 1 || c.gr_write_deferred != 0) return false;
        } else {
            // capture path (allow_graph=true) or env_on=true: whole_rec active even if recording_=true
            if (c.router_scores != 1 || c.pcie_copy2 != 0) return false;
            if (c.shared_append != 1 || c.shared_standalone != 0) return false;
            if (c.moe_defer != 1 || c.moe_sum_standalone != 0) return false;
        }
        if (e.whole_rec_ != prev_whole_rec) return false;
        if (e.rows_of_ != nullptr || e.n_rows_of_ != 0) return false;
        if (e.moe_left_) return false;
        if (g_allow_defer_moe_combine) return false;
        if (g_pending_valid) return false;
        return true;
    }
    if (thr != threw) return false;
    if (!threw) return false;
    // Exception safety: guards restore whole_rec_, allow flag and pending state.
    if (e.whole_rec_ != prev_whole_rec) return false;
    if (g_allow_defer_moe_combine) return false;
    if (g_pending_valid) return false;
    return true;
}

int main() {
    int passed = 0;
    for (int ag = 0; ag < 2; ++ag) {
        for (int env = 0; env < 2; ++env) {
            for (int df2 = 0; df2 < 2; ++df2) {
                for (int thr = 0; thr < 2; ++thr) {
                    for (int prev = 0; prev < 2; ++prev) {
                        if (!verify_case(ag != 0, env != 0, df2 != 0, thr != 0, prev != 0)) {
                            std::fprintf(stderr, "FAIL combo ag=%d env=%d df2=%d thr=%d prev=%d\n",
                                         ag, env, df2, thr, prev);
                            return 1;
                        }
                        passed++;
                    }
                }
            }
        }
    }
    // Anti-vacuous broken model: dropping WholeRecGuard leaves prev=false mutated to true.
    E eb;
    eb.whole_rec_ = false;
    eb.recording_ = false;
    eb.df2_ = false;
    Counters cb;
    g_allow_defer_moe_combine = false;
    g_pending_valid = false;
    broken_no_guard(eb, true, false, cb);
    if (eb.whole_rec_ == true) {
        // Expected: broken path fails to restore prev=false; verify_case rejects this.
    } else {
        std::fprintf(stderr, "anti-vacuous broken model did not misbehave\n");
        return 2;
    }
    std::printf("R3_OK cases=%d\n", passed);
    return 0;
}
'''


# ---------------------------------------------------------------------------
# R4: canonical fixture + mutants
# ---------------------------------------------------------------------------

CANONICAL_FIXTURE = r'''
static inline bool musa_drw2b_eager_whole_rec_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_EAGER_WHOLE_REC");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd] FATAL: invalid HERD_MUSA_DRW2B_EAGER_WHOLE_REC='%s'\n", v);
    std::abort();
}
bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e, int allow_graph) {
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        bool defer_head = !e->df2_;
        e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        e->moe_router(L, sub_m);
        e->moe_shared(L, il, sub_m);
        g_allow_defer_moe_combine = defer_head;
        e->moe_card(L, il, sub_m, false, -1, 0, false);
        e->layer_tail(L, il, sub_m);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);
        flush_pending_moe_combine();
    });
    return true;
}
'''


class TestWaveX24a(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = SEAMS.read_text()

    def test_r1_live_static_contract(self):
        errs = audit_static(self.live)
        self.assertEqual(errs, [], f"live seams.cpp static contract violations: {errs}")

    def test_r2_fail_closed_env_cct(self):
        seams = strip_comments(self.live)
        env_fn = extract_function(seams, "musa_drw2b_eager_whole_rec_enabled")
        self.assertIsNotNone(env_fn, "live seams.cpp missing musa_drw2b_eager_whole_rec_enabled")
        exe = compile_env_probe(env_fn)

        def run(val):
            env = dict(os.environ)
            if val is None:
                env.pop("HERD_MUSA_DRW2B_EAGER_WHOLE_REC", None)
            else:
                env["HERD_MUSA_DRW2B_EAGER_WHOLE_REC"] = val
            return subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)

        for val, expected in [(None, 1), ("", 1), ("1", 1), ("0", 0)]:
            r = run(val)
            self.assertEqual(r.returncode, 0, f"val={val!r} rc={r.returncode} err={r.stderr[:300]}")
            self.assertIn(f"RES={expected}", r.stdout, f"val={val!r} out={r.stdout!r}")

        for val in ["2", "-1", "true", "01", "1 ", "abc"]:
            r = run(val)
            self.assertNotEqual(r.returncode, 0, f"invalid {val!r} must abort/nonzero")
            self.assertTrue(r.stderr.strip(), f"invalid {val!r} must print diagnostic to stderr")

    def test_r3_cpp20_ubsan_oracle_16_combos_x_prev(self):
        h = hashlib.sha256(R3_CPP.encode("utf-8")).hexdigest()[:16]
        src = CACHE_DIR / f"x24a_r3_{h}.cpp"
        exe = CACHE_DIR / f"x24a_r3_{h}"
        if not exe.exists():
            src.write_text(R3_CPP)
            r = subprocess.run(
                ["g++", "-std=c++20", "-O1", "-g", "-fsanitize=undefined,address",
                 "-fno-sanitize-recover=all", str(src), "-o", str(exe)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r.returncode, 0, f"R3 compile failed: {r.stderr[:1000]}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, f"R3 oracle failed rc={r.returncode} out={r.stdout!r} err={r.stderr[:800]}")
        self.assertIn("R3_OK cases=32", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self):
        clean_errs = audit_static(CANONICAL_FIXTURE)
        self.assertEqual(clean_errs, [], f"canonical fixture not clean: {clean_errs}")

        mutants: List[Tuple[str, str, str, str]] = []

        def add(name: str, old: str, new: str, expected_rule: str):
            mutants.append((name, old, new, expected_rule))

        add("M01_ENV_VAR_TYPO", '"HERD_MUSA_DRW2B_EAGER_WHOLE_REC"',
            '"HERD_MUSA_DRW2B_EAGER_WHOLE_RECX"', "R1_ENV_VAR_MISSING")
        add("M02_ENV_DROP_DEFAULT", "if (!v || v[0] == '\\0') return true;",
            "if (!v || v[0] == '\\0') return false;", "R1_ENV_DEFAULT_BAD")
        add("M03_ENV_1_WRONG", "if (v[0] == '1' && v[1] == '\\0') return true;",
            "if (v[0] == '1' && v[1] == '\\0') return false;", "R1_ENV_ACCEPT_1_BAD")
        add("M04_ENV_0_WRONG", "if (v[0] == '0' && v[1] == '\\0') return false;",
            "if (v[0] == '0' && v[1] == '\\0') return true;", "R1_ENV_ACCEPT_0_BAD")
        add("M05_ENV_DROP_ABORT", "std::abort();", "return true;", "R1_ENV_INVALID_NO_ABORT")
        add("M06_ENV_DROP_STDERR", 'std::fprintf(stderr, "[herd] FATAL: invalid HERD_MUSA_DRW2B_EAGER_WHOLE_REC=\'%s\'\\n", v);',
            "(void)v;", "R1_ENV_INVALID_NO_STDERR")
        add("M07_ASSIGN_REVERT_RECORDING",
            "e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;",
            "e->whole_rec_ = e->recording_;", "R1_WHOLE_REC_ASSIGN_NOT_GATED")
        add("M08_ASSIGN_HARDCODE_TRUE",
            "e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;",
            "e->whole_rec_ = true;", "R1_WHOLE_REC_ASSIGN_NOT_GATED")
        add("M09_DROP_WHOLE_REC_GUARD",
            "struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};",
            "", "R1_WHOLE_REC_GUARD_MISSING")
        add("M10_DROP_DEFER_GUARD",
            "        DeferMoeCombineGuard dmcg{};\n",
            "", "R1_DEFER_GUARD_MISSING")
        add("M11_ASSIGN_AFTER_ROUTER",
            "        e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;\n"
            "        e->rows_of_ = nullptr;\n"
            "        e->n_rows_of_ = 0;\n"
            "        e->moe_router(L, sub_m);\n",
            "        e->rows_of_ = nullptr;\n"
            "        e->n_rows_of_ = 0;\n"
            "        e->moe_router(L, sub_m);\n"
            "        e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;\n",
            "R1_WHOLE_REC_ASSIGN_BEFORE_ROUTER_BAD")
        add("M12_DROP_ROWS_OF_CLEAR", "        e->rows_of_ = nullptr;\n", "",
            "R1_ROWS_OF_CLEAR_MISSING")
        add("M13_DROP_ALLOW_DEFER_SET", "        g_allow_defer_moe_combine = defer_head;\n", "",
            "R1_ALLOW_DEFER_SET_MISSING")
        add("M14_DROP_LAYER_TAIL", "        e->layer_tail(L, il, sub_m);\n", "",
            "R1_LAYER_TAIL_MISSING")
        add("M15_DROP_FINAL_FLUSH",
            "        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);\n"
            "        flush_pending_moe_combine();\n",
            "        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);\n",
            "R1_FINAL_FLUSH_MISSING")

        for name, old, new, expected in mutants:
            self.assertIn(old, CANONICAL_FIXTURE, f"{name}: fixture anchor not found")
            mutated = CANONICAL_FIXTURE.replace(old, new, 1)
            codes = [c for c, _ in audit_static(mutated)]
            self.assertIn(expected, codes, f"{name}: expected {expected}, got {codes}")


if __name__ == "__main__":
    unittest.main()
