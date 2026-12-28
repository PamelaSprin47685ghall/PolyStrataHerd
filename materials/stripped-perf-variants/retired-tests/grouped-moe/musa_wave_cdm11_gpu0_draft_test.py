#!/usr/bin/env python3
"""Adversarial CCT + C++17 host subprocess + mathematical oracle + state-machine
+ Meta-QA suite for Wave CDM-11 (`HERD_MUSA_B2_GPU0_DRAFT=1`: GPU0 independent
blk.40-only mini-engine `e_dr0` for zero-bubble B=2 PP=2 Tik-Tok draft overlap).

Ordered Requirements (Algorithm G axes, error-prone subsets prioritized):
  R1_ENV_FAILCLOSED      : `HERD_MUSA_B2_GPU0_DRAFT` declared in `musa_sym_pp.hpp`
                           (with non-MUSA inline stub returning false) and strictly
                           fail-closed in `musa_sym_pp.hip`: unset/""/"0" -> false (rc=0),
                           "1" -> true (rc=0), any other value -> stderr naming env +
                           SIGABRT. Verified via live C++17 g++ subprocess probe (13 cases).
  R2_HN_DMA_LIFECYCLE    : Reverse GPU1->GPU0 2-Engine Direct DMA D2D for blk.40 `hn_`:
                           `SymPpRuntime` double-buffered `pp_hn_inbox0[2]`, `pp_hn_flag0`,
                           `pp_hn_seq_rx0` (GPU0), `pp_hn_seq_tx1` (GPU1), `kSymPpHostAtSlots>=6`;
                           `sym_pp_protect_hn1`, `sym_pp_send_hn_to_gpu0_async` (dma_st[1],
                           ev_ready[1], ev_dma_done[1], UVA `cudaMemcpyDeviceToDevice`,
                           zero `cudaMemcpyPeerAsync`/`musaMemcpyPeerAsync`),
                           `sym_pp_wait_hn_dma_done`, `sym_pp_recv_hn_on_gpu0_async`
                           (16B-aligned fused wait+copy + fallback), and device-correct
                           `sym_cleanup_all()` teardown with zero BO leaks.
  R3_GPU0_MINI_ENGINE    : `e_dr0` lifecycle in `seams.cpp`: `musa_gpu0_draft_{mu,map,lookup,
                           destroy,init}` gating (`!sym_tp2`, `sym_pp_gpu0_draft`, `dev0/1`,
                           `!basinkv`, `kv_ring==0`, `kv_rs==0`, `sym_pp_is_ready`), load
                           options (`layer_split.clear()`, `draft=true`, `vram_pool=false`,
                           `lo_=q4_1->n_layer_`, `end_=-1`, `split_=false`), post-load checks
                           + failure `reset()`, `musa_engine_open` hook, and Mystery-2
                           destroy order (`musa_gpu0_draft_destroy(e)` strictly BEFORE
                           `sym_cleanup_all` & `drop_recordings` in `herd_musa_pre_engine_destroy`).
  R4_BLK40_KV_HN_SYNC    : `sync_blk40_kv_and_hn`: src drain, dst `hold`/`end_read`/`cover`
                           with `max_context` guard, all 5 scalar metadata fields (`pos_`,
                           `ahead_pos_`, `ahead_tok_`, `images_`, `images_set_`), UVA D2D
                           `hn_[0]` (0 `PeerAsync`), all 10 KV/indexer planes via `Engine::bufs_`
                           `(bytes, per)` (`per==0` full, `per==1` exact `[r_from, r_to)`,
                           `per>1` ceil blocks clamped to `max_blk`), PLUS poka-yoke
                           `ahead_pos_` KV coverage (never copy `ahead_pos_ >= pos_` while
                           omitting row `ahead_pos_` from KV sync), plus byte-level roundtrip
                           oracle and 4 off-by-one counterexamples.
  R5_TIKTOK_OVERLAP_EDGE : `sym_pp_window_stage1` graph-external `sym_pp_send_hn_to_gpu0_async`
                           + pre-graph `sym_pp_protect_hn1`; `at_slot_base=4` isolation on
                           GPU0 (`stage0 [0..1]`, `DRW2 [2..3]`, `DRFT [4..5]`); `N==2` gating;
                           `keep_gpu1_main_only` (zero `draft_rows`); true overlap order
                           (`stage1(nxt)` strictly before `cudaEventSynchronize(ev_dr0)`);
                           GPU0 same-card event serialization (`ev_st0_done`, `ev_dr0`);
                           exit drains (Prime early & Final: `wait_hn_dma_done`, `recv_hn`,
                           `keep_dr0`, `dr0_drw2_dirty` restore, `sync_blk40_kv_and_hn`);
                           PLUS adversarial edge-sync invariants:
                             (a) `want_next_cur && !has_dr` (e.g. `max_new - 1` tail beat)
                                 MUST synchronize `ev_dr0` before next beat overwrites
                                 `pp_hn_inbox0[mb_cur]`;
                             (b) `!want_next_cur` exit drain MUST serialize final
                                 `keep_gpu0(nxt)` on `st0` after `ev_dr0` (last `keep_dr0(cur)`).
                           Plus pure-Python CCT sequence-conservation simulator (6 scenarios
                           + 4 fault counterexamples).
  R6_META_QA             : 2 stylistically distinct compliant Goldens (0% false positives across
                           all R1-R5 audits + live g++ C++17 env probe) + 15 single-fault
                           adversarial mutants (100% deterministic kill rate).
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"

HDR_SYM_PP = SRC_DIR / "musa_sym_pp.hpp"
SRC_SYM_PP = SRC_DIR / "musa_sym_pp.hip"
SRC_SEAMS = SRC_DIR / "seams.cpp"

ENV_GPU0_DRAFT = "HERD_MUSA_B2_GPU0_DRAFT"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED",
    "R2_HN_DMA_LIFECYCLE",
    "R3_GPU0_MINI_ENGINE",
    "R4_BLK40_KV_HN_SYNC",
    "R5_TIKTOK_OVERLAP_EDGE",
    "R6_META_QA",
)

BLK40_PLANES = (
    "k_codes",
    "k_scales",
    "v_codes",
    "v_scales",
    "keys",
    "vals",
    "k_q4",
    "v_q4",
    "idx_pool",
    "idx_raw_ring",
)


# =============================================================================
# Shared C/C++ lexical & brace-balanced parsing helpers
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == q:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_brace_body_from(clean_src: str, start_pos: int) -> Optional[Tuple[int, int, str]]:
    """Given a position at or before '{', return (open_brace_idx, close_brace_idx, body_with_braces)."""
    n = len(clean_src)
    i = start_pos
    in_str: Optional[str] = None
    while i < n:
        ch = clean_src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == ";":
                return None
            elif ch == "{":
                break
        i += 1
    if i >= n or clean_src[i] != "{":
        return None
    open_idx = i
    depth = 0
    in_str = None
    while i < n:
        ch = clean_src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return (open_idx, i + 1, clean_src[open_idx : i + 1])
        i += 1
    return None


def extract_function(clean_src: str, func_name: str, require_body: bool = True) -> Optional[str]:
    """Extract signature + brace-balanced body for a C/C++ function definition."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip plain call expressions preceded by '.', '->', '=', 'return', '(', '!', ',', '?'
        prefix = clean_src[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix.endswith((".", "->", "=", "!", "(", ",", "?", ":", "&&", "||")):
            continue
        if re.search(r"\b(?:return|if|while|for|switch|catch|sizeof|decltype)\s*$", prefix):
            continue
        # Match balanced parameter list
        p = m.end() - 1
        depth = 0
        n = len(clean_src)
        while p < n:
            if clean_src[p] == "(":
                depth += 1
            elif clean_src[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        if depth != 0:
            continue
        # Find '{' before ';'
        body = extract_brace_body_from(clean_src, p)
        if body is None:
            if not require_body:
                semi = clean_src.find(";", p)
                if semi != -1:
                    return clean_src[m.start() : semi + 1]
            continue
        _, end_idx, _ = body
        # Include return type prefix on the same line
        line_start = clean_src.rfind("\n", 0, m.start()) + 1
        return clean_src[line_start:end_idx]
    return None


def extract_block_after(clean_src: str, anchor_regex: str) -> Optional[str]:
    """Find first match of anchor_regex and return its brace-balanced body."""
    m = re.search(anchor_regex, clean_src, flags=re.S)
    if not m:
        return None
    res = extract_brace_body_from(clean_src, m.end())
    return res[2] if res else None


def extract_all_blocks_after(clean_src: str, anchor_regex: str) -> List[Tuple[int, int, str]]:
    """Find all matches of anchor_regex and return (match_start, block_end, body) tuples."""
    out: List[Tuple[int, int, str]] = []
    for m in re.finditer(anchor_regex, clean_src, flags=re.S):
        res = extract_brace_body_from(clean_src, m.end())
        if res:
            out.append((m.start(), res[1], res[2]))
    return out


# =============================================================================
# R1: HERD_MUSA_B2_GPU0_DRAFT Fail-Closed Source Audit + Live C++17 Probe
# =============================================================================


@dataclass(frozen=True)
class EnvCase:
    label: str
    val: Optional[str]  # None => unset
    expect_abort: bool
    expect_enabled: bool = False


R1_ENV_CCT_CASES: Tuple[EnvCase, ...] = (
    EnvCase("unset", None, expect_abort=False, expect_enabled=False),
    EnvCase("empty", "", expect_abort=False, expect_enabled=False),
    EnvCase("zero", "0", expect_abort=False, expect_enabled=False),
    EnvCase("one", "1", expect_abort=False, expect_enabled=True),
    EnvCase("two", "2", expect_abort=True),
    EnvCase("neg_one", "-1", expect_abort=True),
    EnvCase("true_word", "true", expect_abort=True),
    EnvCase("false_word", "false", expect_abort=True),
    EnvCase("yes_word", "yes", expect_abort=True),
    EnvCase("on_word", "on", expect_abort=True),
    EnvCase("leading_zero_01", "01", expect_abort=True),
    EnvCase("trailing_space", "1 ", expect_abort=True),
    EnvCase("leading_space", " 1", expect_abort=True),
)


def audit_r1_env_source(hpp_src: str, hip_src: str) -> List[str]:
    errs: List[str] = []
    c_hpp = strip_cpp_comments(hpp_src)
    c_hip = strip_cpp_comments(hip_src)

    # Header: MUSA declaration + non-MUSA inline false stub
    if not re.search(r"\bbool\s+sym_pp_gpu0_draft_enabled_by_env\s*\(\s*\)\s*noexcept\s*;", c_hpp):
        errs.append("R1_HPP_DECL_MISSING: musa_sym_pp.hpp missing MUSA declaration of sym_pp_gpu0_draft_enabled_by_env")
    if not re.search(
        r"\binline\s+bool\s+sym_pp_gpu0_draft_enabled_by_env\s*\(\s*\)\s*noexcept\s*\{\s*return\s+false\s*;\s*\}",
        c_hpp,
    ):
        errs.append("R1_HPP_NONMUSA_STUB_MISSING: musa_sym_pp.hpp missing non-MUSA inline false stub")

    fn = extract_function(c_hip, "sym_pp_gpu0_draft_enabled_by_env")
    if not fn:
        errs.append("R1_HIP_DEF_MISSING: sym_pp_gpu0_draft_enabled_by_env definition missing in musa_sym_pp.hip")
        return errs

    if f'"{ENV_GPU0_DRAFT}"' not in fn:
        errs.append("R1_ENV_NAME_MISSING: sym_pp_gpu0_draft_enabled_by_env does not query HERD_MUSA_B2_GPU0_DRAFT")
    if "std::abort(" not in fn and "abort(" not in fn:
        errs.append("R1_NO_ABORT_FAILCLOSED: sym_pp_gpu0_draft_enabled_by_env must call std::abort() on invalid value")
    if "stderr" not in fn:
        errs.append("R1_NO_STDERR_DIAG: invalid HERD_MUSA_B2_GPU0_DRAFT must log diagnostic to stderr before abort")
    # Must check full string termination (v[1] == '\0' or strcmp == 0), never only v[0] == '1'
    strict_match = bool(
        re.search(r"v\[1\]\s*==\s*'\\0'|std::strcmp|strcmp\s*\(", fn)
    )
    if not strict_match:
        errs.append("R1_PREFIX_PARSE_BUG: env parser must reject trailing chars ('1 ', '01') via v[1]=='\\0' or strcmp")
    return errs


def run_r1_cpp_env_probe(hip_src: str) -> List[str]:
    """Compile live sym_pp_gpu0_draft_enabled_by_env() into a host C++17 binary and run all 13 CCT cases."""
    errs: List[str] = []
    c_hip = strip_cpp_comments(hip_src)
    fn = extract_function(c_hip, "sym_pp_gpu0_draft_enabled_by_env")
    if not fn:
        return ["R1_PROBE_EXTRACT_FAILED: cannot extract sym_pp_gpu0_draft_enabled_by_env()"]

    harness_cpp = (
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <cstring>\n"
        f"{fn}\n"
        "int main() {\n"
        "    const bool on = sym_pp_gpu0_draft_enabled_by_env();\n"
        '    std::printf("ENABLED=%d\\n", on ? 1 : 0);\n'
        "    return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cdm11_r1_probe_") as td:
        src_path = pathlib.Path(td) / "probe.cpp"
        bin_path = pathlib.Path(td) / "probe"
        src_path.write_text(harness_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            return [f"R1_PROBE_COMPILE_FAILED: {comp.stderr.strip()}"]

        for case in R1_ENV_CCT_CASES:
            env = dict(os.environ)
            if case.val is None:
                env.pop(ENV_GPU0_DRAFT, None)
            else:
                env[ENV_GPU0_DRAFT] = case.val
            proc = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=10)
            if case.expect_abort:
                aborted = proc.returncode == -signal.SIGABRT or proc.returncode == 128 + signal.SIGABRT
                if not aborted:
                    errs.append(
                        f"R1_PROBE_NO_ABORT[{case.label}]: val={case.val!r} expected SIGABRT, got rc={proc.returncode} stdout={proc.stdout!r}"
                    )
                if ENV_GPU0_DRAFT not in proc.stderr or "FATAL" not in proc.stderr.upper():
                    errs.append(
                        f"R1_PROBE_BAD_STDERR[{case.label}]: expected stderr naming {ENV_GPU0_DRAFT} & FATAL, got {proc.stderr!r}"
                    )
            else:
                if proc.returncode != 0:
                    errs.append(
                        f"R1_PROBE_UNEXPECTED_FAIL[{case.label}]: val={case.val!r} expected rc=0, got rc={proc.returncode} stderr={proc.stderr!r}"
                    )
                want_out = f"ENABLED={1 if case.expect_enabled else 0}"
                if proc.stdout.strip() != want_out:
                    errs.append(
                        f"R1_PROBE_WRONG_BOOL[{case.label}]: val={case.val!r} expected {want_out!r}, got {proc.stdout.strip()!r}"
                    )
    return errs


# =============================================================================
# R2: Reverse GPU1->GPU0 hn 2-Engine DMA + Device-Correct Cleanup Audit
# =============================================================================


def audit_r2_hn_dma_lifecycle(hpp_src: str, hip_src: str) -> List[str]:
    errs: List[str] = []
    c_hpp = strip_cpp_comments(hpp_src)
    c_hip = strip_cpp_comments(hip_src)

    # 1. MTT S80 hard rule: NEVER call cudaMemcpyPeerAsync / musaMemcpyPeerAsync / cudaMemcpyPeer
    if re.search(r"\b(?:cuda|musa)MemcpyPeer(?:Async)?\s*\(", c_hip):
        errs.append("R2_FORBIDDEN_PEER_MEMCPY: musa_sym_pp.hip calls cudaMemcpyPeer/Async (-22 EINVAL on MTT S80)")

    # 2. Header declarations + non-MUSA stubs for all 4 reverse hn DMA APIs
    for api_name in (
        "sym_pp_protect_hn1",
        "sym_pp_send_hn_to_gpu0_async",
        "sym_pp_wait_hn_dma_done",
        "sym_pp_recv_hn_on_gpu0_async",
    ):
        if len(re.findall(rf"\b{api_name}\s*\(", c_hpp)) < 2:
            errs.append(f"R2_HPP_API_OR_STUB_MISSING: musa_sym_pp.hpp needs MUSA decl + non-MUSA stub for {api_name}")

    # 3. SymPpRuntime fields & h_at slot capacity (>= 6 for stage0[0..1], DRW2[2..3], GPU0 DRFT[4..5])
    m_slots = re.search(r"\bkSymPpHostAtSlots\s*=\s*(\d+)", c_hip)
    if not m_slots or int(m_slots.group(1)) < 6:
        errs.append("R2_HOST_AT_SLOTS_TOO_SMALL: kSymPpHostAtSlots must be >= 6 so GPU0 DRFT at_slot_base=4 never OOBs")

    rt_body = extract_block_after(c_hip, r"\bstruct\s+SymPpRuntime\b")
    if not rt_body:
        errs.append("R2_RUNTIME_STRUCT_MISSING: SymPpRuntime struct missing")
    else:
        for fld in ("pp_hn_inbox0", "pp_hn_inbox_bytes", "pp_hn_seq_tx1", "pp_hn_flag0", "pp_hn_seq_rx0"):
            if not re.search(rf"\b{fld}\b", rt_body):
                errs.append(f"R2_RUNTIME_FIELD_MISSING: SymPpRuntime missing reverse hn field `{fld}`")

    # 4. sym_pp_init_runtime allocation on correct devices (dev0: inbox0/flag0/seq_rx0; dev1: seq_tx1)
    init_fn = extract_function(c_hip, "sym_pp_init_runtime")
    if not init_fn:
        errs.append("R2_INIT_FN_MISSING: sym_pp_init_runtime missing")
    else:
        if "pp_hn_inbox_bytes" not in init_fn:
            errs.append("R2_INIT_HN_BYTES_MISSING: sym_pp_init_runtime does not set pp_hn_inbox_bytes")
        d0_blk = extract_block_after(init_fn, r"\bif\s*\(\s*d\s*==\s*0\s*\)")
        if not d0_blk:
            errs.append("R2_INIT_DEV0_BRANCH_MISSING: sym_pp_init_runtime missing `if (d == 0)` allocation block")
        else:
            for req in ("pp_hn_inbox0", "pp_hn_flag0", "pp_hn_seq_rx0"):
                if f"cudaMalloc(&rt.{req}" not in d0_blk and f"cudaMalloc((void**)&rt.{req}" not in d0_blk:
                    errs.append(f"R2_INIT_DEV0_ALLOC_MISSING: GPU0 branch missing cudaMalloc for rt.{req}")
            for req in ("pp_hn_flag0", "pp_hn_seq_rx0"):
                if not re.search(rf"cudaMemset\s*\(\s*rt\.{req}\s*,\s*0\b", d0_blk):
                    errs.append(f"R2_INIT_DEV0_MEMSET_MISSING: GPU0 branch missing cudaMemset(0) for rt.{req}")
        # Device 1 branch follows `if (d == 0) { ... } else { ... }`
        m_else = re.search(r"\bif\s*\(\s*d\s*==\s*0\s*\)", init_fn)
        d1_blk = None
        if m_else:
            b0 = extract_brace_body_from(init_fn, m_else.end())
            if b0:
                d1_blk = extract_block_after(init_fn[b0[1] :], r"^\s*else\b")
        if not d1_blk:
            errs.append("R2_INIT_DEV1_BRANCH_MISSING: sym_pp_init_runtime missing GPU1 else allocation block")
        else:
            if "cudaMalloc(&rt.pp_hn_seq_tx1" not in d1_blk and "cudaMalloc((void**)&rt.pp_hn_seq_tx1" not in d1_blk:
                errs.append("R2_INIT_DEV1_TX1_MISSING: GPU1 branch missing cudaMalloc for rt.pp_hn_seq_tx1")
            if not re.search(r"cudaMemset\s*\(\s*rt\.pp_hn_seq_tx1\s*,\s*0\b", d1_blk):
                errs.append("R2_INIT_DEV1_TX1_MEMSET_MISSING: GPU1 branch missing cudaMemset(0) for rt.pp_hn_seq_tx1")

    # 5. sym_pp_protect_hn1
    prot_fn = extract_function(c_hip, "sym_pp_protect_hn1")
    if not prot_fn:
        errs.append("R2_PROTECT_HN1_MISSING: sym_pp_protect_hn1 missing")
    else:
        for tok, code in (
            ("dma_armed[1]", "R2_PROTECT_ARMED_MISSING"),
            ("ev_dma_done[1]", "R2_PROTECT_EV_MISSING"),
            ("cudaStreamWaitEvent", "R2_PROTECT_WAIT_MISSING"),
            ("cudaSetDevice(1)", "R2_PROTECT_DEV1_MISSING"),
        ):
            if tok not in prot_fn:
                errs.append(f"{code}: sym_pp_protect_hn1 missing `{tok}`")

    # 6. sym_pp_send_hn_to_gpu0_async (2-Engine Tell-Not-Ask on GPU1 dma_st[1], UVA D2D payload + 4B flag)
    send_fn = extract_function(c_hip, "sym_pp_send_hn_to_gpu0_async")
    if not send_fn:
        errs.append("R2_SEND_HN_MISSING: sym_pp_send_hn_to_gpu0_async missing")
    else:
        for tok, code in (
            ("pp_hn_inbox_bytes", "R2_SEND_BOUNDS_MISSING"),
            ("cudaSetDevice(1)", "R2_SEND_DEV1_MISSING"),
            ("sym_bump_seq_kernel", "R2_SEND_BUMP_MISSING"),
            ("pp_hn_seq_tx1", "R2_SEND_TX1_MISSING"),
            ("ev_ready[1]", "R2_SEND_EV_READY_MISSING"),
            ("dma_st[1]", "R2_SEND_DMA_ST1_MISSING"),
            ("cudaStreamWaitEvent", "R2_SEND_FORK_WAIT_MISSING"),
            ("pp_hn_inbox0", "R2_SEND_INBOX0_MISSING"),
            ("pp_hn_flag0", "R2_SEND_FLAG0_MISSING"),
            ("ev_dma_done[1]", "R2_SEND_EV_DONE_MISSING"),
            ("dma_armed[1]", "R2_SEND_ARMED_MISSING"),
        ):
            if tok not in send_fn:
                errs.append(f"{code}: sym_pp_send_hn_to_gpu0_async missing `{tok}`")
        d2d_copies = re.findall(r"cudaMemcpyAsync\s*\([^;]*?cudaMemcpyDeviceToDevice", send_fn, flags=re.S)
        if len(d2d_copies) < 2:
            errs.append(
                f"R2_SEND_D2D_COUNT: expected >=2 UVA cudaMemcpyDeviceToDevice copies (payload + 4B flag), found {len(d2d_copies)}"
            )
        # Verify payload copy precedes 4B flag copy (release ordering!)
        p_idx = send_fn.find("pp_hn_inbox0")
        f_idx = send_fn.find("pp_hn_flag0")
        if p_idx == -1 or f_idx == -1 or p_idx > f_idx:
            errs.append("R2_SEND_PAYLOAD_FLAG_ORDER: payload DMA (pp_hn_inbox0) must precede 4B flag DMA (pp_hn_flag0)")

    # 7. sym_pp_wait_hn_dma_done
    wait_fn = extract_function(c_hip, "sym_pp_wait_hn_dma_done")
    if not wait_fn:
        errs.append("R2_WAIT_HN_MISSING: sym_pp_wait_hn_dma_done missing")
    else:
        for tok, code in (
            ("dma_armed[1]", "R2_WAIT_ARMED_MISSING"),
            ("ev_dma_done[1]", "R2_WAIT_EV_MISSING"),
            ("cudaEventSynchronize", "R2_WAIT_SYNC_MISSING"),
            ("cudaSetDevice(1)", "R2_WAIT_DEV1_MISSING"),
        ):
            if tok not in wait_fn:
                errs.append(f"{code}: sym_pp_wait_hn_dma_done missing `{tok}`")

    # 8. sym_pp_recv_hn_on_gpu0_async
    recv_fn = extract_function(c_hip, "sym_pp_recv_hn_on_gpu0_async")
    if not recv_fn:
        errs.append("R2_RECV_HN_MISSING: sym_pp_recv_hn_on_gpu0_async missing")
    else:
        for tok, code in (
            ("pp_hn_inbox_bytes", "R2_RECV_BOUNDS_MISSING"),
            ("cudaSetDevice(0)", "R2_RECV_DEV0_MISSING"),
            ("sym_wait_flag_and_copy_r_kernel", "R2_RECV_FUSED_WAIT_MISSING"),
            ("sym_wait_flag_backoff_kernel", "R2_RECV_FALLBACK_WAIT_MISSING"),
            ("pp_hn_flag0", "R2_RECV_FLAG0_MISSING"),
            ("pp_hn_seq_rx0", "R2_RECV_RX0_MISSING"),
            ("pp_hn_inbox0", "R2_RECV_INBOX0_MISSING"),
            ("cudaMemcpyDeviceToDevice", "R2_RECV_FALLBACK_D2D_MISSING"),
        ):
            if tok not in recv_fn:
                errs.append(f"{code}: sym_pp_recv_hn_on_gpu0_async missing `{tok}`")

    # 9. sym_cleanup_all device-correct teardown (zero BO leaks!)
    clean_fn = extract_function(c_hip, "sym_cleanup_all")
    if not clean_fn:
        errs.append("R2_CLEANUP_MISSING: sym_cleanup_all missing")
    else:
        cd0 = extract_block_after(clean_fn, r"\bif\s*\(\s*d\s*==\s*0\s*\)")
        if not cd0:
            errs.append("R2_CLEANUP_DEV0_MISSING: sym_cleanup_all missing `if (d == 0)` branch")
        else:
            for fld in ("pp_hn_inbox0", "pp_hn_flag0", "pp_hn_seq_rx0"):
                if not re.search(rf"cudaFree\s*\(\s*rt\.{fld}", cd0):
                    errs.append(f"R2_CLEANUP_DEV0_FREE_MISSING: sym_cleanup_all GPU0 branch leaks rt.{fld}")
            if "pp_hn_inbox_bytes = 0" not in cd0:
                errs.append("R2_CLEANUP_BYTES_RESET_MISSING: sym_cleanup_all does not reset rt.pp_hn_inbox_bytes = 0")
        m_c0 = re.search(r"\bif\s*\(\s*d\s*==\s*0\s*\)", clean_fn)
        cd1 = None
        if m_c0:
            b0 = extract_brace_body_from(clean_fn, m_c0.end())
            if b0:
                cd1 = extract_block_after(clean_fn[b0[1] :], r"^\s*else\b")
        if not cd1:
            errs.append("R2_CLEANUP_DEV1_MISSING: sym_cleanup_all missing GPU1 else branch")
        else:
            if not re.search(r"cudaFree\s*\(\s*rt\.pp_hn_seq_tx1", cd1):
                errs.append("R2_CLEANUP_DEV1_FREE_MISSING: sym_cleanup_all GPU1 branch leaks rt.pp_hn_seq_tx1")

    return errs


# =============================================================================
# R3: GPU0 blk.40 Mini-Engine `e_dr0` Lifecycle & Mystery-2 Destroy Order Audit
# =============================================================================


def audit_r3_gpu0_mini_engine(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)

    for fn_name in (
        "musa_gpu0_draft_mu",
        "musa_gpu0_draft_map",
        "musa_gpu0_draft_lookup",
        "musa_gpu0_draft_destroy",
        "musa_gpu0_draft_init",
    ):
        if not extract_function(clean, fn_name):
            errs.append(f"R3_FN_MISSING: seams.cpp missing `{fn_name}`")

    # musa_gpu0_draft_destroy: move out of lock, sync dr0->st_ on dev 0, dr0.reset()
    dest_fn = extract_function(clean, "musa_gpu0_draft_destroy")
    if dest_fn:
        for pat, code in (
            (r"std::move\s*\(", "R3_DESTROY_MOVE_OUT_LOCK"),
            (r"cudaSetDevice\s*\(\s*0\s*\)", "R3_DESTROY_DEV0"),
            (r"cudaStreamSynchronize\s*\(", "R3_DESTROY_STREAM_SYNC"),
            (r"dr0\.reset\s*\(\s*\)", "R3_DESTROY_RESET"),
        ):
            if not re.search(pat, dest_fn):
                errs.append(f"{code}: musa_gpu0_draft_destroy missing `{pat}`")

    # musa_gpu0_draft_init: gating + load options + post-load validation + failure reset
    init_fn = extract_function(clean, "musa_gpu0_draft_init")
    if init_fn:
        required_patterns = (
            (r"sym_tp2_enabled_by_env\s*\(\s*\)", "R3_INIT_GATE_TP2"),
            (r"sym_pp_gpu0_draft_enabled_by_env\s*\(\s*\)", "R3_INIT_GATE_ENV"),
            (r"basinkv", "R3_INIT_GATE_BASINKV"),
            (r"kv_ring\s*\(\s*\)", "R3_INIT_GATE_KVRING"),
            (r"kv_rs_\s*!=\s*0", "R3_INIT_GATE_KVRS"),
            (r"sym_pp_init_runtime\s*\(\s*false\s*\)", "R3_INIT_RUNTIME"),
            (r"cudaSetDevice\s*\(\s*0\s*\)", "R3_INIT_DEV0"),
            (r"layer_split\.clear\s*\(\s*\)", "R3_OPT_CLEAR_SPLIT"),
            (r"\.draft\s*=\s*true\s*;", "R3_OPT_DRAFT_TRUE"),
            (r"\.vram_pool\s*=\s*false\s*;", "R3_OPT_VRAM_POOL_FALSE"),
            (r"lo_\s*=\s*q4_1->n_layer_\s*;", "R3_OPT_LO_BLK40"),
            (r"end_\s*=\s*-1\s*;", "R3_OPT_END_NEG1"),
            (r"split_\s*=\s*false\s*;", "R3_OPT_SPLIT_FALSE"),
            (r"->load\s*\(", "R3_CALL_LOAD"),
            (r"all_cached\s*\(\s*\)", "R3_VAL_ALL_CACHED"),
            (r"imma_lookup_u4_experts\s*\(", "R3_VAL_U4_EXPERTS"),
            (r"musa_layer_slots\s*\(", "R3_VAL_LAYER_SLOTS"),
            (r"imma_lookup_u4_dense\s*\(", "R3_VAL_U4_DENSE"),
            (r"dr0\.reset\s*\(\s*\)", "R3_VAL_FAIL_RESET"),
        )
        for pat, code in required_patterns:
            if not re.search(pat, init_fn):
                errs.append(f"{code}: musa_gpu0_draft_init missing requirement `{pat}`")

    # musa_engine_open hook
    open_fn = extract_function(clean, "musa_engine_open")
    if not open_fn or "musa_gpu0_draft_init(" not in open_fn:
        errs.append("R3_ENGINE_OPEN_HOOK_MISSING: musa_engine_open does not call musa_gpu0_draft_init")

    # Mystery-2 destroy order in herd_musa_pre_engine_destroy:
    # musa_gpu0_draft_destroy(e) MUST execute strictly BEFORE sym_cleanup_all and drop_recordings!
    pre_fn = extract_function(clean, "herd_musa_pre_engine_destroy")
    if not pre_fn:
        errs.append("R3_PRE_DESTROY_MISSING: herd_musa_pre_engine_destroy missing")
    else:
        idx_dr0 = pre_fn.find("musa_gpu0_draft_destroy(")
        idx_sym = pre_fn.find("herd_musa_sym_cleanup_all(")
        if idx_sym == -1:
            idx_sym = pre_fn.find("sym_cleanup_all(")
        idx_drop = pre_fn.find("drop_recordings(")
        if idx_dr0 == -1:
            errs.append("R3_PRE_DESTROY_DR0_MISSING: herd_musa_pre_engine_destroy never calls musa_gpu0_draft_destroy")
        else:
            if idx_sym != -1 and idx_dr0 > idx_sym:
                errs.append(
                    "R3_MYSTERY2_ORDER_SYM: musa_gpu0_draft_destroy(e) MUST precede sym_cleanup_all() to avoid Mystery-2 BO leak"
                )
            if idx_drop != -1 and idx_dr0 > idx_drop:
                errs.append(
                    "R3_MYSTERY2_ORDER_DROP: musa_gpu0_draft_destroy(e) MUST precede e->drop_recordings()"
                )

    return errs


# =============================================================================
# R4: sync_blk40_kv_and_hn Audit + Poka-Yoke ahead_pos_ Check + Byte-Level Oracle
# =============================================================================


def audit_r4_sync_blk40_kv_and_hn(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)

    fn = extract_function(clean, "sync_blk40_kv_and_hn")
    if not fn:
        return ["R4_SYNC_FN_MISSING: sync_blk40_kv_and_hn missing in seams.cpp"]

    # Zero cudaMemcpyPeer / musaMemcpyPeerAsync (S80 -22 EINVAL!)
    if re.search(r"\b(?:cuda|musa)MemcpyPeer(?:Async)?\s*\(", fn):
        errs.append("R4_FORBIDDEN_PEER_MEMCPY: sync_blk40_kv_and_hn calls cudaMemcpyPeerAsync (-22 EINVAL on S80)")

    # Src drain + dst bind/cover/max_context + sync
    for pat, code in (
        (r"src->hold\s*\(\s*seq\s*\)", "R4_SRC_HOLD_MISSING"),
        (r"cudaStreamSynchronize\s*\([^;]*src->st_", "R4_SRC_DRAIN_MISSING"),
        (r"dst->hold\s*\(\s*seq\s*\)", "R4_DST_HOLD_MISSING"),
        (r"dst->end_read\s*\(\s*\)", "R4_DST_END_READ_MISSING"),
        (r"dst->opt_\.max_context", "R4_MAX_CONTEXT_GUARD_MISSING"),
        (r"dst->cover\s*\(", "R4_DST_COVER_MISSING"),
        (r"dst->hn_\s*,\s*src->hn_[^;]*cudaMemcpyDeviceToDevice", "R4_HN_UVA_D2D_MISSING"),
        (r"cudaStreamSynchronize\s*\(\s*dst_st\s*\)", "R4_DST_SYNC_MISSING"),
    ):
        if not re.search(pat, fn, flags=re.S):
            errs.append(f"{code}: sync_blk40_kv_and_hn missing `{pat}`")

    # All 5 scalar sequence metadata fields
    for pat, code in (
        (r"dst->pos_\s*=\s*src->pos_\s*;", "R4_META_POS_MISSING"),
        (r"dst->ahead_pos_\s*=", "R4_META_AHEAD_POS_MISSING"),
        (r"dst->ahead_tok_\s*=\s*src->ahead_tok_\s*;", "R4_META_AHEAD_TOK_MISSING"),
        (r"dst->images_\s*=\s*src->images_\s*;", "R4_META_IMAGES_MISSING"),
        (r"(?:\+\+dst->images_set_|dst->images_set_\+\+)", "R4_META_IMAGES_SET_MISSING"),
    ):
        if not re.search(pat, fn):
            errs.append(f"{code}: sync_blk40_kv_and_hn missing scalar sync `{pat}`")

    # All 10 blk.40 KV & indexer planes
    for plane in BLK40_PLANES:
        if not re.search(rf"\bbs\.{plane}\b", fn) or not re.search(rf"\bbd\.{plane}\b", fn):
            errs.append(f"R4_PLANE_MISSING[{plane}]: sync_blk40_kv_and_hn omits blk.40 plane `{plane}`")

    # Engine::bufs_ exact (bytes, per) lookup and all 3 per regimes (per==0, per==1, per>1 ceil + clamp)
    if "bufs_" not in fn:
        errs.append("R4_BUFS_LOOKUP_MISSING: sync_blk40_kv_and_hn must inspect Engine::bufs_ (bytes, per)")
    if not re.search(r"\b(?:s_per|per)\s*==\s*0\b", fn):
        errs.append("R4_PER0_REGIME_MISSING: missing per == 0 full-buffer branch (idx_raw_ring)")
    if not re.search(r"\b(?:s_per|per)\s*==\s*1\b", fn):
        errs.append("R4_PER1_REGIME_MISSING: missing per == 1 per-row [r_from, r_to) branch")
    # Ceil division for strided block planes (idx_pool): MUST be (r_to + per - 1) / per, NOT floor r_to / per!
    if not re.search(r"\(\s*r_to\s*\+\s*(?:s_per|per)\s*-\s*1\s*\)\s*/\s*(?:s_per|per)", fn):
        errs.append("R4_PER_GT1_CEIL_MISSING: strided block plane (per > 1) must use ceil (r_to + per - 1) / per")
    if not re.search(r"\(\s*cap_rows\s*\+\s*(?:s_per|per)\s*-\s*1\s*\)\s*/\s*(?:s_per|per)", fn):
        errs.append("R4_PER_GT1_MAXBLK_CLAMP_MISSING: strided block plane must clamp b_to against max_blk")

    return errs


def audit_r4_ahead_pos_kv_pokayoke(seams_src: str) -> List[str]:
    """Adversarial poka-yoke audit for BUG-1:
    When `sync_blk40_kv_and_hn` copies `dst->ahead_pos_ = src->ahead_pos_`, `ahead_pos_ == pos_`
    asserts that row `ahead_pos_` is ALREADY populated in dst's blk.40 KV cache (so `draft_rows`
    skips writing row `first=0`). If `r_to` only covers `[pos_from, pos_to)` and callers pass
    `pos_to = p_end` (e.g. Prime early exit or stage0(cur) early break when `ahead_pos_ == p_end`),
    row `p_end` is NOT copied while `dst->ahead_pos_` still claims it is -> silent KV garbage!

    Satisfied by ANY valid design:
      (A) Inside `sync_blk40_kv_and_hn`: extend `eff_pos_to` / `r_to` (and `need_rows`) to include
          `src->ahead_pos_ + 1` whenever `src->ahead_pos_ >= 0`; OR
      (B) Inside `sync_blk40_kv_and_hn`: invalidate `dst->ahead_pos_ = -1` whenever `src->ahead_pos_`
          is outside `[r_from, r_to)` (or unconditionally reset `dst->ahead_pos_ = -1`); OR
      (C) Every call site of `sync_blk40_kv_and_hn` explicitly passes `ahead_pos_ + 1` in `pos_to`.
    """
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)
    fn = extract_function(clean, "sync_blk40_kv_and_hn")
    if not fn:
        return ["R4_AHEAD_POKA_FN_MISSING: sync_blk40_kv_and_hn missing"]

    # Check Strategy (A): extends range with src->ahead_pos_ + 1
    extends_to_ahead = bool(re.search(r"src->ahead_pos_\s*\+\s*1", fn))
    # Check Strategy (B): clears dst->ahead_pos_ = -1 when not covered (or always)
    invalidates_uncovered_ahead = bool(
        re.search(r"dst->ahead_pos_\s*=\s*-1\s*;", fn)
        or re.search(r"dst->ahead_pos_\s*=\s*[^;]*\?[^;]*:\s*-1\s*;", fn)
    )
    if extends_to_ahead or invalidates_uncovered_ahead:
        return errs

    # Check Strategy (C): verify EVERY call site covers ahead_pos_ + 1
    calls = list(re.finditer(r"\bsync_blk40_kv_and_hn\s*\(([^;]*)\)", clean))
    uncovered_calls: List[str] = []
    for m in calls:
        # Skip the function definition itself
        prefix = clean[max(0, m.start() - 16) : m.start()]
        if re.search(r"\bbool\s+$", prefix):
            continue
        arg_str = m.group(1)
        if "ahead_pos_" not in arg_str:
            uncovered_calls.append(arg_str.strip())

    if uncovered_calls or not calls:
        errs.append(
            "R4_AHEAD_POS_KV_DROP_BUG: sync_blk40_kv_and_hn unconditionally copies "
            "`dst->ahead_pos_ = src->ahead_pos_` without extending KV copy range to "
            "`src->ahead_pos_ + 1` (or invalidating dst->ahead_pos_ = -1 when uncovered); "
            f"call sites pass `pos_to` without ahead_pos_ ({len(uncovered_calls)} uncovered call(s)), "
            "causing silent missing blk.40 KV row `p_end` on entry/Prime-early/stage0-break exits"
        )
    return errs


def compute_plane_byte_range(
    per: int,
    elem_bytes: int,
    cap_rows: int,
    pos_from: int,
    pos_to: int,
    ahead_pos: int = -1,
    include_ahead: bool = True,
) -> Tuple[int, int]:
    """Mathematical oracle for `sync_blk40_kv_and_hn` plane byte-range calculation."""
    eff_to = pos_to
    if include_ahead and ahead_pos >= 0:
        eff_to = max(eff_to, ahead_pos + 1)
    r_from = max(0, pos_from)
    r_to = min(max(0, eff_to), cap_rows)
    if per == 0:
        return (0, elem_bytes)
    if per == 1:
        if r_to > r_from:
            return (r_from * elem_bytes, (r_to - r_from) * elem_bytes)
        return (0, 0)
    max_blk = (cap_rows + per - 1) // per
    b_from = r_from // per
    b_to = min((r_to + per - 1) // per, max_blk)
    if b_to > b_from:
        return (b_from * elem_bytes, (b_to - b_from) * elem_bytes)
    return (0, 0)


@dataclass
class SimBlk40State:
    pos: int
    ahead_pos: int
    ahead_tok: int
    hn0: bytearray
    planes: Dict[str, bytearray]
    meta: Dict[str, Tuple[int, int]]  # plane -> (bytes_per_unit, per)
    cap_rows: int


def simulate_blk40_sync(
    src: SimBlk40State,
    dst: SimBlk40State,
    pos_from: int,
    pos_to: int,
    *,
    buggy_floor: bool = False,
    buggy_per0_slice: bool = False,
    buggy_no_maxblk: bool = False,
    buggy_drop_ahead: bool = False,
) -> None:
    """Byte-accurate simulator of `sync_blk40_kv_and_hn(src -> dst)` with optional fault injection."""
    dst.pos = src.pos
    dst.ahead_pos = src.ahead_pos
    dst.ahead_tok = src.ahead_tok
    dst.hn0[:] = src.hn0[:]

    eff_to = pos_to if buggy_drop_ahead else (max(pos_to, src.ahead_pos + 1) if src.ahead_pos >= 0 else pos_to)
    cap = min(src.cap_rows, dst.cap_rows)
    r_from = max(0, pos_from)
    r_to = max(0, eff_to) if buggy_no_maxblk else min(max(0, eff_to), cap)

    for name, s_buf in src.planes.items():
        d_buf = dst.planes[name]
        s_bytes, s_per = src.meta[name]
        if s_per == 0:
            if buggy_per0_slice:
                off = r_from * (s_bytes // max(1, cap))
                length = max(0, r_to - r_from) * (s_bytes // max(1, cap))
            else:
                off, length = 0, s_bytes
        elif s_per == 1:
            off = r_from * s_bytes
            length = max(0, r_to - r_from) * s_bytes
        else:
            max_blk = (cap + s_per - 1) // s_per
            b_from = r_from // s_per
            raw_b_to = (r_to // s_per) if buggy_floor else ((r_to + s_per - 1) // s_per)
            b_to = raw_b_to if buggy_no_maxblk else min(raw_b_to, max_blk)
            off = b_from * s_bytes
            length = max(0, b_to - b_from) * s_bytes
        if length > 0:
            if off + length > len(d_buf) or off + length > len(s_buf):
                raise IndexError(f"OOB plane copy on {name}: [{off}, {off + length}) > {len(d_buf)}")
            d_buf[off : off + length] = s_buf[off : off + length]


# =============================================================================
# R5: Tik-Tok Overlap, Slot Isolation, Edge Sync Invariants & Sequence Simulator
# =============================================================================


def audit_r5_tiktok_overlap_and_isolation(seams_src: str, hip_src: str) -> List[str]:
    errs: List[str] = []
    c_seams = strip_cpp_comments(seams_src)
    c_hip = strip_cpp_comments(hip_src)

    # 1. sym_pp_window_stage1: push_hn_slot / prev_hn_slot, pre-graph protect_hn1,
    #    and strictly GRAPH-EXTERNAL send_hn_to_gpu0_async!
    st1_fn = extract_function(c_seams, "sym_pp_window_stage1")
    if not st1_fn:
        errs.append("R5_STAGE1_MISSING: sym_pp_window_stage1 missing")
    else:
        if "push_hn_slot" not in st1_fn or "prev_hn_slot" not in st1_fn:
            errs.append("R5_STAGE1_HN_PARAMS_MISSING: sym_pp_window_stage1 missing push_hn_slot / prev_hn_slot params")
        idx_prot = st1_fn.find("sym_pp_protect_hn1(")
        idx_exec = st1_fn.find("sym_pp_exec_graph(")
        idx_send = st1_fn.find("sym_pp_send_hn_to_gpu0_async(")
        if idx_prot == -1:
            errs.append("R5_STAGE1_PROTECT_MISSING: sym_pp_window_stage1 missing sym_pp_protect_hn1")
        elif idx_exec != -1 and idx_prot > idx_exec:
            errs.append("R5_STAGE1_PROTECT_IN_GRAPH: sym_pp_protect_hn1 must run BEFORE sym_pp_exec_graph")
        if idx_send == -1:
            errs.append("R5_STAGE1_SEND_MISSING: sym_pp_window_stage1 missing sym_pp_send_hn_to_gpu0_async")
        elif idx_exec != -1:
            # Locate end of sym_pp_exec_graph(...) call via balanced parens
            p = st1_fn.find("(", idx_exec)
            depth = 0
            exec_end = -1
            for k in range(p, len(st1_fn)):
                if st1_fn[k] == "(":
                    depth += 1
                elif st1_fn[k] == ")":
                    depth -= 1
                    if depth == 0:
                        exec_end = k
                        break
            if exec_end == -1 or idx_send < exec_end:
                errs.append(
                    "R5_STAGE1_SEND_INSIDE_GRAPH: sym_pp_send_hn_to_gpu0_async MUST be strictly OUTSIDE sym_pp_exec_graph"
                )

    # 2. sym_pp_draft_step_fused_argmax at_slot_base parameter & GPU0 slot isolation
    drft_fn = extract_function(c_seams, "sym_pp_draft_step_fused_argmax")
    if not drft_fn:
        errs.append("R5_DRFT_FN_MISSING: sym_pp_draft_step_fused_argmax missing")
    else:
        if "at_slot_base" not in drft_fn:
            errs.append("R5_DRFT_AT_SLOT_BASE_MISSING: sym_pp_draft_step_fused_argmax missing at_slot_base param")
        if not re.search(r"\bat_slot\s*=\s*at_slot_base\s*\+", drft_fn):
            errs.append("R5_DRFT_AT_SLOT_FORMULA: sym_pp_draft_step_fused_argmax must compute at_slot = at_slot_base + ...")

    # Verify h_at slot capacity against at_slot_base=4 (slots 4,5) + DRW2 (slots 2,3) + stage0 (slots 0,1)
    m_cap = re.search(r"\bkSymPpHostAtSlots\s*=\s*(\d+)", c_hip)
    if not m_cap or int(m_cap.group(1)) < 6:
        errs.append("R5_AT_SLOT_OOB: kSymPpHostAtSlots < 6 would overflow h_at[0][4..5]")

    # 3. musa_sym_pp_bgen_mtp_tiktok
    tik_fn = extract_function(c_seams, "musa_sym_pp_bgen_mtp_tiktok")
    if not tik_fn:
        errs.append("R5_TIKTOK_FN_MISSING: musa_sym_pp_bgen_mtp_tiktok missing")
        return errs

    # 3a. Gating & event RAII guard
    if not re.search(r"N\s*==\s*2\s*&&\s*!b2_wlen3_ready\s*&&\s*!b2_split_draft_env", tik_fn):
        errs.append("R5_GATE_N2_MISSING: q4_dr0 must be gated on N == 2 && !b2_wlen3_ready && !b2_split_draft_env")
    for tok, code in (
        ("musa_gpu0_draft_lookup(", "R5_LOOKUP_DR0_MISSING"),
        ("ev_st0_done", "R5_EV_ST0_DONE_MISSING"),
        ("ev_dr0", "R5_EV_DR0_MISSING"),
        ("Dr0CleanupGuard", "R5_DR0_RAII_GUARD_MISSING"),
        ("dr0_drw2_dirty", "R5_DRW2_DIRTY_TRACK_MISSING"),
    ):
        if tok not in tik_fn:
            errs.append(f"{code}: musa_sym_pp_bgen_mtp_tiktok missing `{tok}`")

    # 3b. launch_dr0_slot_step0 passes at_slot_base >= 4 (disjoint from stage0 [0..1] and DRW2 [2..3])
    dr0_launch_blk = extract_block_after(tik_fn, r"\blaunch_dr0_slot_step0\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{]*")
    if not dr0_launch_blk:
        errs.append("R5_LAUNCH_DR0_MISSING: launch_dr0_slot_step0 lambda missing")
    else:
        m_call = re.search(r"sym_pp_draft_step_fused_argmax\s*\(([^;]+)\)", dr0_launch_blk, flags=re.S)
        if not m_call:
            errs.append("R5_LAUNCH_DR0_NO_DRFT: launch_dr0_slot_step0 does not call sym_pp_draft_step_fused_argmax")
        else:
            args = [a.strip() for a in m_call.group(1).split(",")]
            if len(args) < 10:
                errs.append("R5_LAUNCH_DR0_AT_SLOT_DEFAULT: launch_dr0_slot_step0 omits explicit at_slot_base (>=4) argument")
            else:
                m_base = re.search(r"\b(\d+)\b", args[9])
                if not m_base or int(m_base.group(1)) < 4:
                    errs.append(
                        f"R5_LAUNCH_DR0_SLOT_COLLISION: at_slot_base={args[9]!r} collides with stage0[0..1]/DRW2[2..3] (need >=4)"
                    )

    # 3c. keep_gpu1_main_only MUST NOT call draft_rows
    k1_blk = extract_block_after(tik_fn, r"\bkeep_gpu1_main_only\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{]*")
    if not k1_blk:
        errs.append("R5_KEEP_GPU1_MAIN_ONLY_MISSING: keep_gpu1_main_only lambda missing")
    elif "draft_rows(" in k1_blk:
        errs.append("R5_KEEP_GPU1_MAIN_HAS_DRAFT: keep_gpu1_main_only must NOT run blk.40 draft_rows on GPU1")

    # 3d. Entry sync e1 -> e_dr0 & Prime push_hn_slot=0
    if not re.search(r"sync_blk40_kv_and_hn\s*\(\s*q4_1\s*,\s*q4_dr0\b", tik_fn):
        errs.append("R5_ENTRY_SYNC_MISSING: missing entry sync_blk40_kv_and_hn(q4_1, q4_dr0, ...)")
    if not re.search(r"use_gpu0_draft\s*\?\s*0\s*:\s*-1", tik_fn):
        errs.append("R5_PRIME_PUSH_HN_MISSING: Prime stage1(S[0]) missing push_hn_slot = use_gpu0_draft ? 0 : -1")

    # 3e. Main steady-state overlap branch `if (N == 2 && use_gpu0_draft)`
    steady_blk = extract_block_after(tik_fn, r"\bif\s*\(\s*N\s*==\s*2\s*&&\s*use_gpu0_draft\s*\)")
    if not steady_blk:
        errs.append("R5_STEADY_GPU0_BRANCH_MISSING: missing `if (N == 2 && use_gpu0_draft)` steady loop branch")
    else:
        idx_k1 = steady_blk.find("keep_gpu1_main_only(")
        idx_st1 = steady_blk.find("sym_pp_window_stage1(")
        idx_k0 = steady_blk.find("keep_gpu0(")
        idx_rec0 = steady_blk.find("cudaEventRecord(ev_st0_done")
        idx_wait0 = steady_blk.find("cudaStreamWaitEvent(st_dr0, ev_st0_done")
        idx_recv = steady_blk.find("sym_pp_recv_hn_on_gpu0_async(")
        idx_sync = steady_blk.find("cudaEventSynchronize(ev_dr0")
        idx_wait_dr = steady_blk.find("cudaStreamWaitEvent(st0, ev_dr0")
        idx_st0 = steady_blk.find("sym_pp_window_stage0(")

        for label, pos in (
            ("keep_gpu1_main_only", idx_k1),
            ("sym_pp_window_stage1", idx_st1),
            ("keep_gpu0", idx_k0),
            ("cudaEventRecord(ev_st0_done)", idx_rec0),
            ("cudaStreamWaitEvent(st_dr0, ev_st0_done)", idx_wait0),
            ("sym_pp_recv_hn_on_gpu0_async", idx_recv),
            ("cudaEventSynchronize(ev_dr0)", idx_sync),
            ("cudaStreamWaitEvent(st0, ev_dr0)", idx_wait_dr),
            ("sym_pp_window_stage0", idx_st0),
        ):
            if pos == -1:
                errs.append(f"R5_STEADY_MISSING[{label}]: steady GPU0 draft branch missing `{label}`")

        # True overlap ordering: GPU1 stage1(nxt) MUST be launched BEFORE waiting on ev_dr0!
        if idx_st1 != -1 and idx_sync != -1 and idx_st1 > idx_sync:
            errs.append(
                "R5_NO_OVERLAP_ORDER: sym_pp_window_stage1(nxt) launched AFTER cudaEventSynchronize(ev_dr0) (destroys overlap!)"
            )
        if idx_k1 != -1 and idx_st1 != -1 and idx_k1 > idx_st1:
            errs.append("R5_K1_AFTER_ST1: keep_gpu1_main_only(cur) must precede stage1(nxt)")
        # GPU0 strict same-card serialization chain
        if min(idx_k0, idx_rec0, idx_wait0, idx_recv) != -1 and not (idx_k0 < idx_rec0 < idx_wait0 < idx_recv):
            errs.append("R5_GPU0_SERIAL_PRE_ORDER: GPU0 chain must follow keep_gpu0 -> record(ev_st0_done) -> wait(st_dr0) -> recv_hn")
        if min(idx_wait_dr, idx_st0) != -1 and idx_wait_dr > idx_st0:
            errs.append("R5_GPU0_SERIAL_POST_ORDER: st0 must wait on ev_dr0 BEFORE launching stage0(cur)")
        # Verify stage1 passes push_hn_slot=mb_nxt, prev_hn_slot=mb_cur
        if not re.search(r"sym_pp_window_stage1\s*\([^;]*\bmb_nxt\b[^;]*\bmb_cur\b", steady_blk, flags=re.S):
            errs.append("R5_STEADY_STAGE1_SLOTS: stage1(nxt) must pass push_hn_slot=mb_nxt and prev_hn_slot=mb_cur")

    # 3f. Final exit drain (after steady loop): wait_hn_dma_done(mb_nxt), recv_hn(mb_nxt),
    #     keep_dr0(nxt), dr0_drw2_dirty restore copy2(hn_ + 2*dh -> hn_), sync_blk40_kv_and_hn(q4_dr0, q4_1)
    gpu0_blocks = extract_all_blocks_after(tik_fn, r"\bif\s*\(\s*use_gpu0_draft\s*\)")
    if len(gpu0_blocks) < 4:
        errs.append(
            f"R5_EXIT_DRAIN_BLOCKS_MISSING: expected >=4 `if (use_gpu0_draft)` blocks (events, entry/prime, prime-early, final-drain), found {len(gpu0_blocks)}"
        )
    else:
        final_drain = gpu0_blocks[-1][2]
        for pat, code in (
            (r"keep_gpu1_main_only\s*\(\s*nxt\b", "R5_FINAL_K1_MAIN_MISSING"),
            (r"sym_pp_wait_hn_dma_done\s*\(\s*mb_nxt\s*\)", "R5_FINAL_WAIT_DMA_MISSING"),
            (r"sym_pp_recv_hn_on_gpu0_async\s*\(\s*mb_nxt\b", "R5_FINAL_RECV_HN_MISSING"),
            (r"keep_dr0\s*\(\s*nxt\b", "R5_FINAL_KEEP_DR0_MISSING"),
            (r"dr0_drw2_dirty", "R5_FINAL_DRW2_DIRTY_RESTORE_MISSING"),
            (r"copy2\s*\(\s*q4_dr0->hn_\s*\+\s*2u?\s*\*\s*dh\s*,\s*q4_dr0->hn_", "R5_FINAL_COPY2_RESTORE_MISSING"),
            (r"sync_blk40_kv_and_hn\s*\(\s*q4_dr0\s*,\s*q4_1\b", "R5_FINAL_SYNC_TO_E1_MISSING"),
        ):
            if not re.search(pat, final_drain):
                errs.append(f"{code}: final exit drain missing `{pat}`")

    return errs


def audit_r5_tiktok_edge_sync_invariants(seams_src: str) -> List[str]:
    """Adversarial concurrency & edge-sync audit targeting BUG-2 and BUG-3:
      (1) BUG-2 (`R5_EDGE_INBOX0_RACE_WHEN_NO_DRAFT`):
          In steady `if (N == 2 && use_gpu0_draft)`, when `want_next_cur == true` but
          `has_dr == false` (e.g. `sl.produced + 1 == sl.max_new`, so `can_guess_next` is false
          yet `cur_alive` is true and loop does NOT break), `st_dr0` still executes
          `recv_hn(mb_cur)` + `keep_dr0(cur)` asynchronously. If the host skips
          `cudaEventSynchronize(ev_dr0)` because it only guards `if (has_dr)`, the next beat
          swaps `mb_cur <-> mb_nxt` and GPU1 `dma_st[1]` immediately overwrites `pp_hn_inbox0[slot]`
          and increments `pp_hn_flag0[slot]` WITHOUT any barrier ensuring GPU0 finished reading
          the prior beat's `pp_hn_inbox0[slot]` -> cross-GPU mailbox data race!
      (2) BUG-3 (`R5_EDGE_EXIT_KEEP0_UNSERIALIZED`):
          When `!want_next_cur` breaks out of the steady loop, `st_dr0` has queued `recv_hn(mb_cur)`
          + `keep_dr0(cur)` and recorded `ev_dr0`, but `if (!want_next_cur) break;` skips
          `cudaStreamWaitEvent(st0, ev_dr0, 0)`. In final exit drain, `keep_gpu0(nxt, kept_nxt)`
          then launches onto GPU0 `st0` without waiting on `ev_dr0`, leaving `st0` and `st_dr0`
          concurrently active on GPU0 (violating same-card strict event serialization on mp_21).
    """
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)
    tik_fn = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if not tik_fn:
        return ["R5_EDGE_TIKTOK_MISSING: musa_sym_pp_bgen_mtp_tiktok missing"]

    steady_blk = extract_block_after(tik_fn, r"\bif\s*\(\s*N\s*==\s*2\s*&&\s*use_gpu0_draft\s*\)")
    if not steady_blk:
        return ["R5_EDGE_STEADY_MISSING: steady GPU0 draft branch missing"]

    # Check (1): `want_next_cur && !has_dr` MUST synchronize ev_dr0 / st_dr0 before next beat reuses mb_cur!
    syncs_when_want_next_no_dr = bool(
        re.search(r"\bif\s*\(\s*(?:has_dr\s*\|\|\s*want_next_cur|want_next_cur\s*\|\|\s*has_dr)\s*\)", steady_blk)
        or re.search(
            r"\belse\s+if\s*\(\s*want_next_cur\s*\)\s*\{[^}]*(?:cudaEventSynchronize\s*\(\s*ev_dr0|cudaStreamSynchronize\s*\(\s*st_dr0)",
            steady_blk,
            flags=re.S,
        )
        or re.search(
            r"\bif\s*\(\s*!has_dr\s*(?:&&\s*want_next_cur)?\s*\)\s*\{?[^;{}]*(?:cudaEventSynchronize\s*\(\s*ev_dr0|cudaStreamSynchronize\s*\(\s*st_dr0)",
            steady_blk,
            flags=re.S,
        )
        or re.search(
            r"\bif\s*\(\s*want_next_cur\s*\)\s*\{[^}]*(?:cudaEventSynchronize\s*\(\s*ev_dr0|cudaStreamSynchronize\s*\(\s*st_dr0)",
            steady_blk,
            flags=re.S,
        )
    )
    if not syncs_when_want_next_no_dr:
        errs.append(
            "R5_EDGE_INBOX0_RACE_WHEN_NO_DRAFT: steady loop only calls cudaEventSynchronize(ev_dr0) "
            "under `if (has_dr)`, so when `want_next_cur && !has_dr` (e.g. max_new-1 tail beat), "
            "next beat launches GPU1 dma_st[1] overwrite of pp_hn_inbox0[mb_cur] without ensuring "
            "GPU0 st_dr0 finished reading it"
        )

    # Check (2): On `!want_next_cur` exit, `st0` MUST wait on `ev_dr0` (or sync `ev_dr0`/`st_dr0`)
    # before final drain launches `keep_gpu0(nxt, kept_nxt)` on GPU0 `st0`!
    serializes_before_break = bool(
        re.search(
            r"\bif\s*\(\s*!want_next_cur\s*\)\s*\{[^}]*(?:cudaStreamWaitEvent\s*\(\s*st0\s*,\s*ev_dr0|cudaEventSynchronize\s*\(\s*ev_dr0|cudaStreamSynchronize\s*\(\s*st_dr0)[^}]*\bbreak\s*;",
            steady_blk,
            flags=re.S,
        )
    )
    gpu0_blocks = extract_all_blocks_after(tik_fn, r"\bif\s*\(\s*use_gpu0_draft\s*\)")
    serializes_in_final_drain = False
    if len(gpu0_blocks) >= 4:
        final_drain = gpu0_blocks[-1][2]
        idx_k0 = final_drain.find("keep_gpu0(")
        if idx_k0 != -1:
            pre_k0 = final_drain[:idx_k0]
            serializes_in_final_drain = bool(
                re.search(
                    r"cudaStreamWaitEvent\s*\(\s*st0\s*,\s*ev_dr0|cudaEventSynchronize\s*\(\s*ev_dr0|cudaStreamSynchronize\s*\(\s*st_dr0",
                    pre_k0,
                )
            )
    if not (serializes_before_break or serializes_in_final_drain):
        errs.append(
            "R5_EDGE_EXIT_KEEP0_UNSERIALIZED: `!want_next_cur` breaks before `cudaStreamWaitEvent(st0, ev_dr0, 0)` "
            "and final exit drain launches `keep_gpu0(nxt)` on GPU0 `st0` without waiting on `ev_dr0`, "
            "allowing concurrent GPU0 st0 & st_dr0 compute streams on mp_21"
        )

    return errs


# =============================================================================
# R5 Pure-Python CCT Sequence-Conservation & Concurrency Simulator
# =============================================================================


@dataclass
class BeatSpec:
    kept: int  # 1 or 2
    drw2_hit: bool = False
    want_next: bool = True
    has_dr: bool = True
    stage0_ok: bool = True


@dataclass
class TikTokSimResult:
    tx: List[int]
    rx: List[int]
    dma_armed: List[bool]
    violations: List[str]
    e1_kv_valid_rows: List[set]
    e1_ahead_pos: List[int]
    dr0_drw2_dirty: List[bool]


def simulate_tiktok_gpu0_draft(
    bursts: Sequence[Sequence[BeatSpec]],
    *,
    init_pos: Tuple[int, int] = (4, 6),
    prime_stage0_s1_fail: bool = False,
    fault_skip_final_recv: bool = False,
    fault_no_overlap_order: bool = False,
    fault_skip_ev_dr0_on_no_dr: bool = False,
    fault_drop_ahead_kv_on_sync: bool = False,
    fault_unserialized_exit_keep0: bool = False,
) -> TikTokSimResult:
    """Discrete-event concurrency & invariant simulator for Wave CDM-11 B=2 GPU0 draft."""
    tx = [0, 0]
    rx = [0, 0]
    dma_armed = [False, False]
    # Whether GPU0 st_dr0 has NOT yet been guaranteed to have finished reading pp_hn_inbox0[slot]
    inbox_unread = [False, False]
    violations: List[str] = []

    e1_pos = [init_pos[0], init_pos[1]]
    e1_ahead = [-1, -1]
    e1_kv = [set(range(init_pos[0])), set(range(init_pos[1]))]
    e1_hn0_valid = [True, True]

    dr0_pos = [0, 0]
    dr0_ahead = [-1, -1]
    dr0_kv: List[set] = [set(), set()]
    dr0_dirty = [False, False]

    def sync_kv(src_is_e1: bool, idx: int, pos_from: int, pos_to: int) -> None:
        if src_is_e1:
            eff_to = pos_to if fault_drop_ahead_kv_on_sync else (max(pos_to, e1_ahead[idx] + 1) if e1_ahead[idx] >= 0 else pos_to)
            dr0_pos[idx] = e1_pos[idx]
            dr0_ahead[idx] = e1_ahead[idx]
            for r in range(pos_from, eff_to):
                if r in e1_kv[idx]:
                    dr0_kv[idx].add(r)
        else:
            eff_to = pos_to if fault_drop_ahead_kv_on_sync else (max(pos_to, dr0_ahead[idx] + 1) if dr0_ahead[idx] >= 0 else pos_to)
            e1_pos[idx] = dr0_pos[idx]
            e1_ahead[idx] = dr0_ahead[idx]
            for r in range(pos_from, eff_to):
                if r in dr0_kv[idx]:
                    e1_kv[idx].add(r)
            if dr0_dirty[idx]:
                e1_hn0_valid[idx] = False
                violations.append(f"SIM_DIRTY_HN0_SYNCED[slot={idx}]")
            if e1_ahead[idx] >= 0 and e1_ahead[idx] not in e1_kv[idx]:
                violations.append(f"SIM_AHEAD_KV_MISSING[slot={idx},row={e1_ahead[idx]}]")

    def send_hn(slot: int, prev_slot: int) -> None:
        if prev_slot >= 0 and dma_armed[prev_slot]:
            dma_armed[prev_slot] = False
        if inbox_unread[slot]:
            violations.append(f"SIM_INBOX0_OVERWRITE_RACE[slot={slot}]")
        tx[slot] += 1
        dma_armed[slot] = True
        inbox_unread[slot] = True

    def recv_hn(slot: int) -> None:
        rx[slot] += 1
        if rx[slot] > tx[slot]:
            violations.append(f"SIM_RX_EXCEEDS_TX[slot={slot},tx={tx[slot]},rx={rx[slot]}]")

    for b_idx, beats in enumerate(bursts):
        # Cross-burst precondition: previous burst must conserve tx==rx and clear dma_armed
        for s in (0, 1):
            if tx[s] != rx[s]:
                violations.append(f"SIM_BURST_ENTRY_DESYNC[burst={b_idx},slot={s},tx={tx[s]},rx={rx[s]}]")

        enter_pos = [e1_pos[0], e1_pos[1]]
        for idx in (0, 1):
            dr0_kv[idx] = set()
            sync_kv(True, idx, 0, enter_pos[idx])
            # Prime draft step 0 populates row dr0_pos[idx]
            dr0_kv[idx].add(dr0_pos[idx])
            dr0_ahead[idx] = dr0_pos[idx]

        # Prime stage1(S[0], mb=0)
        send_hn(0, -1)

        if prime_stage0_s1_fail:
            # Prime early exit
            dma_armed[0] = False
            recv_hn(0)
            inbox_unread[0] = False
            dr0_pos[0] += 1
            dr0_ahead[0] = -1
            for idx in (0, 1):
                sync_kv(False, idx, enter_pos[idx], dr0_pos[idx])
            continue

        cur, nxt = 0, 1
        mb_cur, mb_nxt = 0, 1
        st_dr0_in_flight = False

        for step_i, beat in enumerate(beats):
            # Track whether stage1(nxt) launched before ev_dr0 sync
            stage1_launched = False
            if not fault_no_overlap_order:
                send_hn(mb_nxt, mb_cur)
                stage1_launched = True

            # GPU0 st_dr0 receives mb_cur
            recv_hn(mb_cur)
            dr0_dirty[cur] = False
            st_dr0_in_flight = True

            if beat.want_next and beat.drw2_hit and beat.kept == 2:
                dr0_kv[cur].add(dr0_pos[cur] + 1)
                dr0_kv[cur].add(dr0_pos[cur] + 2)
                dr0_pos[cur] += 2
                dr0_ahead[cur] = dr0_pos[cur]
                dr0_dirty[cur] = True
                did_sync = True
            else:
                for k in range(beat.kept):
                    dr0_kv[cur].add(dr0_pos[cur] + k)
                dr0_pos[cur] += beat.kept
                dr0_ahead[cur] = -1
                if beat.want_next and beat.has_dr:
                    dr0_kv[cur].add(dr0_pos[cur])
                    dr0_ahead[cur] = dr0_pos[cur]
                    did_sync = True
                elif beat.want_next and not beat.has_dr:
                    did_sync = not fault_skip_ev_dr0_on_no_dr
                else:
                    did_sync = False

            if did_sync:
                if not stage1_launched:
                    violations.append(f"SIM_NO_OVERLAP[burst={b_idx},beat={step_i}]")
                inbox_unread[mb_cur] = False
                st_dr0_in_flight = False

            if fault_no_overlap_order and not stage1_launched:
                send_hn(mb_nxt, mb_cur)

            if not beat.want_next:
                break
            if not beat.stage0_ok:
                break

            cur, nxt = nxt, cur
            mb_cur, mb_nxt = mb_nxt, mb_cur

        # Final exit drain
        if st_dr0_in_flight and fault_unserialized_exit_keep0:
            violations.append(f"SIM_UNSERIALIZED_EXIT_KEEP0[burst={b_idx}]")
        # Clear st_dr0_in_flight after proper event serialization
        inbox_unread[mb_cur] = False
        st_dr0_in_flight = False

        dma_armed[mb_nxt] = False
        if not fault_skip_final_recv:
            recv_hn(mb_nxt)
            inbox_unread[mb_nxt] = False
        dr0_kv[nxt].add(dr0_pos[nxt])
        dr0_pos[nxt] += 1
        dr0_ahead[nxt] = -1
        dr0_dirty[nxt] = False
        # Restore any dirty DRW2 hn_[0]
        for idx in (0, 1):
            if dr0_dirty[idx]:
                dr0_dirty[idx] = False
        for idx in (0, 1):
            sync_kv(False, idx, enter_pos[idx], dr0_pos[idx])

    for s in (0, 1):
        if tx[s] != rx[s]:
            violations.append(f"SIM_FINAL_SEQ_MISMATCH[slot={s},tx={tx[s]},rx={rx[s]}]")

    return TikTokSimResult(
        tx=tx,
        rx=rx,
        dma_armed=dma_armed,
        violations=violations,
        e1_kv_valid_rows=e1_kv,
        e1_ahead_pos=e1_ahead,
        dr0_drw2_dirty=dr0_dirty,
    )


# =============================================================================
# R6 Meta-QA: Two Stylistically Distinct Compliant Goldens + 15 Single Mutants
# =============================================================================

GOLDEN_A_HPP = r"""
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
bool sym_pp_gpu0_draft_enabled_by_env() noexcept;
bool sym_pp_protect_hn1(int prev_slot, void* st1) noexcept;
bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept;
void sym_pp_wait_hn_dma_done(int slot) noexcept;
bool sym_pp_recv_hn_on_gpu0_async(int slot, float* hn0, size_t bytes, void* st0) noexcept;
#else
inline bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
inline bool sym_pp_protect_hn1(int, void*) noexcept { return false; }
inline bool sym_pp_send_hn_to_gpu0_async(int, const float*, size_t, void*) noexcept { return false; }
inline void sym_pp_wait_hn_dma_done(int) noexcept {}
inline bool sym_pp_recv_hn_on_gpu0_async(int, float*, size_t, void*) noexcept { return false; }
#endif
}
"""

GOLDEN_A_HIP = r"""
constexpr int kSymPpSlots = 2;
constexpr int kSymPpHostAtSlots = 8;

struct SymPpRuntime {
    uint8_t* pp_hn_inbox0[kSymPpSlots] = {nullptr, nullptr};
    size_t pp_hn_inbox_bytes = 0;
    uint32_t* pp_hn_seq_tx1 = nullptr;
    uint32_t* pp_hn_flag0 = nullptr;
    uint32_t* pp_hn_seq_rx0 = nullptr;
};

bool sym_pp_gpu0_draft_enabled_by_env() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_B2_GPU0_DRAFT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_B2_GPU0_DRAFT='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return enabled;
}

bool sym_pp_init_runtime(bool with_ep2) noexcept {
    rt.pp_hn_inbox_bytes = size_t(8) * 4u * 2048u * sizeof(float);
    for (int d = 0; d < 2; ++d) {
        if (d == 0) {
            for (int s = 0; s < kSymPpSlots; ++s) {
                cudaMalloc(&rt.pp_hn_inbox0[s], rt.pp_hn_inbox_bytes);
            }
            cudaMalloc(&rt.pp_hn_flag0, kSymPpSlots * sizeof(uint32_t));
            cudaMalloc(&rt.pp_hn_seq_rx0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_flag0, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_rx0, 0, kSymPpSlots * sizeof(uint32_t));
        } else {
            cudaMalloc(&rt.pp_hn_seq_tx1, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_tx1, 0, kSymPpSlots * sizeof(uint32_t));
        }
    }
    return true;
}

void sym_cleanup_all() noexcept {
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (d == 0) {
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (rt.pp_hn_inbox0[s]) { cudaFree(rt.pp_hn_inbox0[s]); rt.pp_hn_inbox0[s] = nullptr; }
            }
            rt.pp_hn_inbox_bytes = 0;
            if (rt.pp_hn_flag0) { cudaFree(rt.pp_hn_flag0); rt.pp_hn_flag0 = nullptr; }
            if (rt.pp_hn_seq_rx0) { cudaFree(rt.pp_hn_seq_rx0); rt.pp_hn_seq_rx0 = nullptr; }
        } else {
            if (rt.pp_hn_seq_tx1) { cudaFree(rt.pp_hn_seq_tx1); rt.pp_hn_seq_tx1 = nullptr; }
        }
    }
}

bool sym_pp_protect_hn1(int prev_slot, void* st1) noexcept {
    if (!rt.dma_armed[1][prev_slot]) return true;
    cudaSetDevice(1);
    const auto err = cudaStreamWaitEvent(static_cast<cudaStream_t>(st1), rt.ev_dma_done[1][prev_slot], 0);
    rt.dma_armed[1][prev_slot] = false;
    return err == cudaSuccess;
}

bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept {
    if (bytes == 0 || bytes > rt.pp_hn_inbox_bytes) return false;
    cudaSetDevice(1);
    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    cudaStream_t ds1 = rt.dma_st[1];
    sym_bump_seq_kernel<<<1, 32, 0, cs1>>>(rt.pp_hn_seq_tx1, slot);
    cudaEventRecord(rt.ev_ready[1][slot], cs1);
    cudaStreamWaitEvent(ds1, rt.ev_ready[1][slot], 0);
    cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, ds1);
    cudaMemcpyAsync(rt.pp_hn_flag0 + slot, rt.pp_hn_seq_tx1 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds1);
    cudaEventRecord(rt.ev_dma_done[1][slot], ds1);
    rt.dma_armed[1][slot] = true;
    return true;
}

void sym_pp_wait_hn_dma_done(int slot) noexcept {
    if (!rt.dma_armed[1][slot]) return;
    cudaSetDevice(1);
    cudaEventSynchronize(rt.ev_dma_done[1][slot]);
    rt.dma_armed[1][slot] = false;
}

bool sym_pp_recv_hn_on_gpu0_async(int slot, float* hn0, size_t bytes, void* st0) noexcept {
    if (bytes == 0 || bytes > rt.pp_hn_inbox_bytes) return false;
    cudaSetDevice(0);
    if ((bytes & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs0>>>(rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot, rt.pp_hn_inbox0[slot], hn0, bytes >> 4);
    } else {
        sym_wait_flag_backoff_kernel<<<1, 32, 0, cs0>>>(rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot);
        cudaMemcpyAsync(hn0, rt.pp_hn_inbox0[slot], bytes, cudaMemcpyDeviceToDevice, cs0);
    }
    return true;
}
"""

GOLDEN_A_SEAMS = r"""
bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks,
                          int slot = 0, int out_row_off = 0, float* snap_dst = nullptr, int snap_key = 0,
                          bool split_lmhead = false,
                          int push_hn_slot = -1, int prev_hn_slot = -1) {
    if (prev_hn_slot >= 0 && !gm::sym_pp_protect_hn1(prev_hn_slot, e1->st_)) return false;
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        e1->output_rows(0, t, e1->xn_);
    });
    if (push_hn_slot >= 0 && e1->draft_ && e1->hn_) {
        if (!gm::sym_pp_send_hn_to_gpu0_async(push_hn_slot, e1->hn_ + dh, size_t(t) * dh * sizeof(float), e1->st_)) return false;
    }
    return true;
}

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0,
                                    bool need_own = true,
                                    int at_slot_base = 0) {
    const int at_slot = at_slot_base + ((host_slot >= 0) ? (host_slot & 1) : 0);
    return at_slot >= 0;
}

std::mutex& musa_gpu0_draft_mu() { static std::mutex mu; return mu; }
std::unordered_map<const Engine*, std::unique_ptr<Qwen4>>& musa_gpu0_draft_map() {
    static std::unordered_map<const Engine*, std::unique_ptr<Qwen4>> m; return m;
}
Qwen4* musa_gpu0_draft_lookup(const Engine* e0) noexcept { return nullptr; }
void musa_gpu0_draft_destroy(const Engine* e0) noexcept {
    std::unique_ptr<Qwen4> dr0;
    { dr0 = std::move(it->second); }
    if (dr0) {
        cudaSetDevice(0);
        if (dr0->st_) cudaStreamSynchronize(static_cast<cudaStream_t>(dr0->st_));
        dr0.reset();
    }
}

bool musa_gpu0_draft_init(Engine* e0, const Options& o) noexcept {
    if (!e0 || gm::sym_tp2_enabled_by_env() || !gm::sym_pp_gpu0_draft_enabled_by_env()) return false;
    if (e0->opt_.basinkv || q4_0->kv_ring() != 0 || q4_1->kv_rs_ != 0) return false;
    if (!gm::sym_pp_init_runtime(false) || !gm::sym_pp_is_ready()) return false;
    cudaSetDevice(0);
    Options do_opt = o;
    do_opt.layer_split.clear();
    do_opt.draft = true;
    do_opt.vram_pool = false;
    dr0->lo_ = q4_1->n_layer_;
    dr0->end_ = -1;
    dr0->split_ = false;
    dr0->load(do_opt);
    const bool ok = dr0->all_cached() && gm::imma_lookup_u4_experts(dr0.get(), il) &&
                    musa_layer_slots(dr0.get(), il) && gm::imma_lookup_u4_dense(dr0->output_.p);
    if (!ok) { dr0.reset(); return false; }
    return true;
}

bool sync_blk40_kv_and_hn(Qwen4* src, Qwen4* dst, int seq, int64_t pos_from, int64_t pos_to) noexcept {
    cudaSetDevice(src->device_);
    src->hold(seq);
    cudaStreamSynchronize(static_cast<cudaStream_t>(src->st_));
    cudaSetDevice(dst->device_);
    dst->hold(seq);
    dst->end_read();
    const int64_t eff_to = (src->ahead_pos_ >= 0) ? std::max<int64_t>(pos_to, src->ahead_pos_ + 1) : pos_to;
    const int64_t need_rows = std::max<int64_t>(eff_to, src->pos_) + 3;
    if (need_rows > dst->opt_.max_context) return false;
    dst->cover(need_rows);
    dst->pos_ = src->pos_;
    dst->ahead_pos_ = src->ahead_pos_;
    dst->ahead_tok_ = src->ahead_tok_;
    dst->images_ = src->images_;
    ++dst->images_set_;
    cudaStream_t dst_st = static_cast<cudaStream_t>(dst->st_);
    cudaMemcpyAsync(dst->hn_, src->hn_, hn_bytes, cudaMemcpyDeviceToDevice, dst_st);
    for (const auto& b : src->bufs_) {}
    const std::pair<const void*, void*> planes[] = {
        {bs.k_codes, bd.k_codes}, {bs.k_scales, bd.k_scales},
        {bs.v_codes, bd.v_codes}, {bs.v_scales, bd.v_scales},
        {bs.keys, bd.keys}, {bs.vals, bd.vals},
        {bs.k_q4, bd.k_q4}, {bs.v_q4, bd.v_q4},
        {bs.idx_pool, bd.idx_pool}, {bs.idx_raw_ring, bd.idx_raw_ring},
    };
    const int64_t cap_rows = std::min(src->kv_rows_, dst->kv_rows_);
    const int64_t r_from = std::max<int64_t>(0, pos_from);
    const int64_t r_to = std::min<int64_t>(std::max<int64_t>(0, eff_to), cap_rows);
    if (s_per == 0) { byte_off = 0; byte_len = s_bytes; }
    else if (s_per == 1) { byte_off = size_t(r_from) * s_bytes; byte_len = size_t(r_to - r_from) * s_bytes; }
    else {
        const int64_t max_blk = (cap_rows + s_per - 1) / s_per;
        const int64_t b_from = r_from / s_per;
        const int64_t b_to = std::min<int64_t>((r_to + s_per - 1) / s_per, max_blk);
        byte_off = size_t(b_from) * s_bytes; byte_len = size_t(b_to - b_from) * s_bytes;
    }
    cudaStreamSynchronize(dst_st);
    return true;
}

std::unique_ptr<Engine> musa_engine_open(const Options& o) {
    auto eng = original_engine_open(o);
    (void)musa_gpu0_draft_init(eng.get(), o);
    return eng;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, const void* slots_vec, int slot_count, bool (*is_eos_fn)(const void*, int32_t)) {
    Qwen4* q4_dr0 = (N == 2 && !b2_wlen3_ready && !b2_split_draft_env && q4_1) ? musa_gpu0_draft_lookup(&e0) : nullptr;
    bool use_gpu0_draft = (q4_dr0 != nullptr);
    cudaEvent_t ev_st0_done = nullptr, ev_dr0 = nullptr;
    bool dr0_drw2_dirty[2] = {false, false};
    if (use_gpu0_draft) {
        cudaEventCreateWithFlags(&ev_st0_done, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_dr0, cudaEventDisableTiming);
    }
    struct Dr0CleanupGuard { ~Dr0CleanupGuard() {} } dr0_cg;
    auto launch_dr0_slot_step0 = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        return sym_pp_draft_step_fused_argmax(q4_dr0, sl.next, 0, d_p, h_p, dst_off, host_slot, 0, false, 4);
    };
    auto keep_dr0 = [&](int idx, int kept) { dr0_drw2_dirty[idx] = false; };
    auto keep_gpu1_main_only = [&](int idx, int kept) { e1->pos_ += kept; };
    if (use_gpu0_draft) {
        sync_blk40_kv_and_hn(q4_1, q4_dr0, seq, 0, dr0_pos_enter[idx]);
    }
    sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, true, 0, 0, S[0].snap1, S[0].snap_key, false, use_gpu0_draft ? 0 : -1, -1);
    if (!stage0_ok) {
        if (use_gpu0_draft) {
            gm::sym_pp_wait_hn_dma_done(0);
            gm::sym_pp_recv_hn_on_gpu0_async(0, q4_dr0->hn_ + dh, bytes, st_dr0);
            keep_dr0(0, k0);
            sync_blk40_kv_and_hn(q4_dr0, q4_1, seq, dr0_pos_enter[idx], p_end);
        }
        return true;
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        if (N == 2 && use_gpu0_draft) {
            keep_gpu1_main_only(cur, kept_cur);
            sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key, false, mb_nxt, mb_cur);
            keep_gpu0(cur, kept_cur);
            cudaEventRecord(ev_st0_done, st0);
            cudaStreamWaitEvent(st_dr0, ev_st0_done, 0);
            gm::sym_pp_recv_hn_on_gpu0_async(mb_cur, q4_dr0->hn_ + dh, bytes, st_dr0);
            if (has_dr || want_next_cur) {
                cudaEventSynchronize(ev_dr0);
            }
            if (!want_next_cur) break;
            cudaStreamWaitEvent(st0, ev_dr0, 0);
            sym_pp_window_stage0(&e0, S[cur].toks, S[cur].wlen, nullptr, mb_cur, mb_nxt, S[cur].snap0, S[cur].snap_key, row0_preloaded);
        }
    }
    if (use_gpu0_draft) {
        keep_gpu1_main_only(nxt, kept_nxt);
        cudaStreamWaitEvent(st0, ev_dr0, 0);
        keep_gpu0(nxt, kept_nxt);
        cudaEventRecord(ev_st0_done, st0);
        gm::sym_pp_wait_hn_dma_done(mb_nxt);
        cudaStreamWaitEvent(st_dr0, ev_st0_done, 0);
        gm::sym_pp_recv_hn_on_gpu0_async(mb_nxt, q4_dr0->hn_ + dh, bytes, st_dr0);
        keep_dr0(nxt, kept_nxt);
        for (int idx = 0; idx < N; ++idx) {
            if (dr0_drw2_dirty[idx]) {
                copy2(q4_dr0->hn_ + 2u * dh, q4_dr0->hn_, int(dh), nullptr, nullptr, 0, st_dr0);
                dr0_drw2_dirty[idx] = false;
            }
        }
        sync_blk40_kv_and_hn(q4_dr0, q4_1, seq, dr0_pos_enter[idx], p_end);
    }
    return true;
}

extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    musa_gpu0_draft_destroy(e);
    if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
    e->drop_recordings();
}
"""


def build_golden_b() -> Tuple[str, str, str]:
    """Stylistically distinct compliant Golden B using alternative valid idioms:
    - R1 uses `std::strcmp` instead of `v[0]/v[1]` indexing;
    - R4 invalidates `dst->ahead_pos_ = -1` when uncovered instead of extending `eff_to`;
    - R5 uses `else if (want_next_cur) { cudaEventSynchronize(ev_dr0); }` and
      serializes `cudaStreamWaitEvent(st0, ev_dr0, 0)` directly before `break;` on `!want_next_cur`;
    - R5 uses `at_slot_base = 6` with `kSymPpHostAtSlots = 8`.
    """
    hpp_b = GOLDEN_A_HPP
    hip_b = GOLDEN_A_HIP.replace(
        "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;\n"
        "        if (v[0] == '1' && v[1] == '\\0') return true;",
        "if (!v || std::strcmp(v, \"\") == 0 || std::strcmp(v, \"0\") == 0) return false;\n"
        "        if (std::strcmp(v, \"1\") == 0) return true;",
    )
    seams_b = (
        GOLDEN_A_SEAMS.replace(
            "const int64_t eff_to = (src->ahead_pos_ >= 0) ? std::max<int64_t>(pos_to, src->ahead_pos_ + 1) : pos_to;\n"
            "    const int64_t need_rows = std::max<int64_t>(eff_to, src->pos_) + 3;",
            "const int64_t eff_to = pos_to;\n"
            "    const int64_t need_rows = std::max<int64_t>(eff_to, src->pos_) + 3;",
        )
        .replace(
            "dst->ahead_pos_ = src->ahead_pos_;",
            "dst->ahead_pos_ = (src->ahead_pos_ >= pos_from && src->ahead_pos_ < pos_to) ? src->ahead_pos_ : -1;",
        )
        .replace(
            "if (has_dr || want_next_cur) {\n                cudaEventSynchronize(ev_dr0);\n            }",
            "if (has_dr) {\n                cudaEventSynchronize(ev_dr0);\n            } else if (want_next_cur) {\n                cudaEventSynchronize(ev_dr0);\n            }",
        )
        .replace(
            "if (!want_next_cur) break;",
            "if (!want_next_cur) { cudaStreamWaitEvent(st0, ev_dr0, 0); break; }",
        )
        .replace(
            "keep_gpu1_main_only(nxt, kept_nxt);\n        cudaStreamWaitEvent(st0, ev_dr0, 0);\n        keep_gpu0(nxt, kept_nxt);",
            "keep_gpu1_main_only(nxt, kept_nxt);\n        keep_gpu0(nxt, kept_nxt);",
        )
        .replace(
            "sym_pp_draft_step_fused_argmax(q4_dr0, sl.next, 0, d_p, h_p, dst_off, host_slot, 0, false, 4);",
            "sym_pp_draft_step_fused_argmax(q4_dr0, sl.next, 0, d_p, h_p, dst_off, host_slot, 0, false, 6);",
        )
    )
    return (hpp_b, hip_b, seams_b)


def run_all_audits(hpp_src: str, hip_src: str, seams_src: str) -> List[str]:
    return (
        audit_r1_env_source(hpp_src, hip_src)
        + audit_r2_hn_dma_lifecycle(hpp_src, hip_src)
        + audit_r3_gpu0_mini_engine(seams_src)
        + audit_r4_sync_blk40_kv_and_hn(seams_src)
        + audit_r4_ahead_pos_kv_pokayoke(seams_src)
        + audit_r5_tiktok_overlap_and_isolation(seams_src, hip_src)
        + audit_r5_tiktok_edge_sync_invariants(seams_src)
    )


@dataclass(frozen=True)
class MutantSpec:
    mid: str
    req: str
    expect_prefix: str
    mutate: Callable[[str, str, str], Tuple[str, str, str]]
    run_cpp_probe: bool = False


def build_mutants() -> Tuple[MutantSpec, ...]:
    def rep_hip(old: str, new: str) -> Callable[[str, str, str], Tuple[str, str, str]]:
        def _fn(h: str, p: str, s: str) -> Tuple[str, str, str]:
            assert old in p, f"mutant anchor missing in hip: {old!r}"
            return (h, p.replace(old, new, 1), s)
        return _fn

    def rep_seams(old: str, new: str) -> Callable[[str, str, str], Tuple[str, str, str]]:
        def _fn(h: str, p: str, s: str) -> Tuple[str, str, str]:
            assert old in s, f"mutant anchor missing in seams: {old!r}"
            return (h, p, s.replace(old, new, 1))
        return _fn

    return (
        MutantSpec(
            "M01_R1_NO_ABORT",
            "R1_ENV_FAILCLOSED",
            "R1_NO_ABORT_FAILCLOSED",
            rep_hip("std::abort();", "return false;"),
            run_cpp_probe=True,
        ),
        MutantSpec(
            "M02_R2_PEER_MEMCPY_S80",
            "R2_HN_DMA_LIFECYCLE",
            "R2_FORBIDDEN_PEER_MEMCPY",
            rep_hip(
                "cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, ds1);",
                "cudaMemcpyPeerAsync(rt.pp_hn_inbox0[slot], 0, hn1, 1, bytes, ds1);",
            ),
        ),
        MutantSpec(
            "M03_R2_LEAK_INBOX0",
            "R2_HN_DMA_LIFECYCLE",
            "R2_CLEANUP_DEV0_FREE_MISSING",
            rep_hip(
                "if (rt.pp_hn_inbox0[s]) { cudaFree(rt.pp_hn_inbox0[s]); rt.pp_hn_inbox0[s] = nullptr; }",
                "/* leaked pp_hn_inbox0 */",
            ),
        ),
        MutantSpec(
            "M04_R2_MISSING_TX1_ALLOC",
            "R2_HN_DMA_LIFECYCLE",
            "R2_INIT_DEV1_TX1_MISSING",
            rep_hip(
                "cudaMalloc(&rt.pp_hn_seq_tx1, kSymPpSlots * sizeof(uint32_t));",
                "/* omitted pp_hn_seq_tx1 alloc */",
            ),
        ),
        MutantSpec(
            "M05_R3_MYSTERY2_BAD_ORDER",
            "R3_GPU0_MINI_ENGINE",
            "R3_MYSTERY2_ORDER_SYM",
            rep_seams(
                "musa_gpu0_draft_destroy(e);\n    if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();",
                "if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();\n    musa_gpu0_draft_destroy(e);",
            ),
        ),
        MutantSpec(
            "M06_R3_VRAM_POOL_TRUE",
            "R3_GPU0_MINI_ENGINE",
            "R3_OPT_VRAM_POOL_FALSE",
            rep_seams("do_opt.vram_pool = false;", "do_opt.vram_pool = true;"),
        ),
        MutantSpec(
            "M07_R4_MISSING_IDX_RAW_RING",
            "R4_BLK40_KV_HN_SYNC",
            "R4_PLANE_MISSING[idx_raw_ring]",
            rep_seams("{bs.idx_pool, bd.idx_pool}, {bs.idx_raw_ring, bd.idx_raw_ring},", "{bs.idx_pool, bd.idx_pool},"),
        ),
        MutantSpec(
            "M08_R4_FLOOR_BLOCK_DIV",
            "R4_BLK40_KV_HN_SYNC",
            "R4_PER_GT1_CEIL_MISSING",
            rep_seams("(r_to + s_per - 1) / s_per", "r_to / s_per"),
        ),
        MutantSpec(
            "M09_R4_AHEAD_POS_KV_DROP",
            "R4_BLK40_KV_HN_SYNC",
            "R4_AHEAD_POS_KV_DROP_BUG",
            rep_seams(
                "const int64_t eff_to = (src->ahead_pos_ >= 0) ? std::max<int64_t>(pos_to, src->ahead_pos_ + 1) : pos_to;",
                "const int64_t eff_to = pos_to;",
            ),
        ),
        MutantSpec(
            "M10_R5_SEND_HN_IN_GRAPH",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_STAGE1_SEND_INSIDE_GRAPH",
            rep_seams(
                "sym_pp_exec_graph(e1, wkey, whole_ok, [&] {\n"
                "        e1->output_rows(0, t, e1->xn_);\n"
                "    });\n"
                "    if (push_hn_slot >= 0 && e1->draft_ && e1->hn_) {\n"
                "        if (!gm::sym_pp_send_hn_to_gpu0_async(push_hn_slot, e1->hn_ + dh, size_t(t) * dh * sizeof(float), e1->st_)) return false;\n"
                "    }",
                "sym_pp_exec_graph(e1, wkey, whole_ok, [&] {\n"
                "        e1->output_rows(0, t, e1->xn_);\n"
                "        if (push_hn_slot >= 0) gm::sym_pp_send_hn_to_gpu0_async(push_hn_slot, e1->hn_ + dh, size_t(t) * dh * sizeof(float), e1->st_);\n"
                "    });",
            ),
        ),
        MutantSpec(
            "M11_R5_AT_SLOT_COLLISION",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_LAUNCH_DR0_SLOT_COLLISION",
            rep_seams(
                "sym_pp_draft_step_fused_argmax(q4_dr0, sl.next, 0, d_p, h_p, dst_off, host_slot, 0, false, 4);",
                "sym_pp_draft_step_fused_argmax(q4_dr0, sl.next, 0, d_p, h_p, dst_off, host_slot, 0, false, 0);",
            ),
        ),
        MutantSpec(
            "M12_R5_KEEP1_HAS_DRAFT_ROWS",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_KEEP_GPU1_MAIN_HAS_DRAFT",
            rep_seams(
                "auto keep_gpu1_main_only = [&](int idx, int kept) { e1->pos_ += kept; };",
                "auto keep_gpu1_main_only = [&](int idx, int kept) { e1->draft_rows(S[idx].toks, 0, kept); e1->pos_ += kept; };",
            ),
        ),
        MutantSpec(
            "M13_R5_NO_OVERLAP_SERIAL_WAIT",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_NO_OVERLAP_ORDER",
            rep_seams(
                "keep_gpu1_main_only(cur, kept_cur);\n"
                "            sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key, false, mb_nxt, mb_cur);\n"
                "            keep_gpu0(cur, kept_cur);\n"
                "            cudaEventRecord(ev_st0_done, st0);\n"
                "            cudaStreamWaitEvent(st_dr0, ev_st0_done, 0);\n"
                "            gm::sym_pp_recv_hn_on_gpu0_async(mb_cur, q4_dr0->hn_ + dh, bytes, st_dr0);\n"
                "            if (has_dr || want_next_cur) {\n"
                "                cudaEventSynchronize(ev_dr0);\n"
                "            }",
                "keep_gpu1_main_only(cur, kept_cur);\n"
                "            keep_gpu0(cur, kept_cur);\n"
                "            cudaEventRecord(ev_st0_done, st0);\n"
                "            cudaStreamWaitEvent(st_dr0, ev_st0_done, 0);\n"
                "            gm::sym_pp_recv_hn_on_gpu0_async(mb_cur, q4_dr0->hn_ + dh, bytes, st_dr0);\n"
                "            if (has_dr || want_next_cur) {\n"
                "                cudaEventSynchronize(ev_dr0);\n"
                "            }\n"
                "            sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key, false, mb_nxt, mb_cur);",
            ),
        ),
        MutantSpec(
            "M14_R5_INBOX0_RACE_NO_DR",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_EDGE_INBOX0_RACE_WHEN_NO_DRAFT",
            rep_seams("if (has_dr || want_next_cur) {", "if (has_dr) {"),
        ),
        MutantSpec(
            "M15_R5_EXIT_KEEP0_UNSERIALIZED",
            "R5_TIKTOK_OVERLAP_EDGE",
            "R5_EDGE_EXIT_KEEP0_UNSERIALIZED",
            rep_seams(
                "keep_gpu1_main_only(nxt, kept_nxt);\n        cudaStreamWaitEvent(st0, ev_dr0, 0);\n        keep_gpu0(nxt, kept_nxt);",
                "keep_gpu1_main_only(nxt, kept_nxt);\n        keep_gpu0(nxt, kept_nxt);",
            ),
        ),
    )


# =============================================================================
# Unit Tests (Live Source Audits + Oracles + Simulators + Meta-QA)
# =============================================================================


class WaveCdm11Gpu0DraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = HDR_SYM_PP.read_text(encoding="utf-8")
        cls.hip = SRC_SYM_PP.read_text(encoding="utf-8")
        cls.seams = SRC_SEAMS.read_text(encoding="utf-8")

    # ---- R1: Env fail-closed (source audit + compiled C++17 subprocess probe) ----
    def test_r1_live_env_source_and_cpp_probe(self) -> None:
        src_errs = audit_r1_env_source(self.hpp, self.hip)
        self.assertEqual(src_errs, [], "R1 source failures:\n" + "\n".join(src_errs))
        probe_errs = run_r1_cpp_env_probe(self.hip)
        self.assertEqual(probe_errs, [], "R1 C++17 probe failures:\n" + "\n".join(probe_errs))

    # ---- R2: Reverse GPU1->GPU0 hn DMA & cleanup ----
    def test_r2_live_hn_dma_and_cleanup(self) -> None:
        errs = audit_r2_hn_dma_lifecycle(self.hpp, self.hip)
        self.assertEqual(errs, [], "R2 hn DMA/cleanup failures:\n" + "\n".join(errs))

    # ---- R3: GPU0 blk.40 mini-engine & Mystery-2 teardown order ----
    def test_r3_live_gpu0_mini_engine_and_teardown_order(self) -> None:
        errs = audit_r3_gpu0_mini_engine(self.seams)
        self.assertEqual(errs, [], "R3 mini-engine/Mystery-2 failures:\n" + "\n".join(errs))

    # ---- R4: sync_blk40_kv_and_hn core contract ----
    def test_r4_live_sync_blk40_kv_and_hn_contract(self) -> None:
        errs = audit_r4_sync_blk40_kv_and_hn(self.seams)
        self.assertEqual(errs, [], "R4 sync_blk40_kv_and_hn contract failures:\n" + "\n".join(errs))

    # ---- R4 Adversarial Poka-Yoke: ahead_pos_ KV coverage (BUG-1 detector) ----
    def test_r4_live_sync_ahead_pos_kv_pokayoke(self) -> None:
        errs = audit_r4_ahead_pos_kv_pokayoke(self.seams)
        self.assertEqual(errs, [], "R4 ahead_pos_ poka-yoke failures:\n" + "\n".join(errs))

    # ---- R4 Mathematical Oracle: CCT plane byte ranges + full roundtrip + 4 counterexamples ----
    def test_r4_oracle_plane_ranges_roundtrip_and_counterexamples(self) -> None:
        # Table-driven CCT cases over (per, elem_bytes, cap_rows, pos_from, pos_to, ahead_pos) -> (off, len)
        range_table = (
            # per == 0 (idx_raw_ring): always complete fixed buffer even when pos_from == pos_to
            ("per0_empty_span", 0, 4096, 64, 12, 12, -1, (0, 4096)),
            ("per0_normal", 0, 4096, 64, 0, 17, -1, (0, 4096)),
            # per == 1 (per-row planes): exact [r_from, r_to), clamped to cap_rows
            ("per1_zero_delta", 1, 128, 64, 10, 10, -1, (0, 0)),
            ("per1_ahead_extends", 1, 128, 64, 10, 10, 10, (10 * 128, 128)),
            ("per1_delta", 1, 128, 64, 5, 19, -1, (5 * 128, 14 * 128)),
            ("per1_clamp_cap", 1, 128, 16, 12, 25, -1, (12 * 128, 4 * 128)),
            # per == 16 (strided idx_pool): ceil end block, floor start block, clamped to max_blk
            ("per16_partial_tail", 16, 256, 40, 0, 17, -1, (0, 2 * 256)),
            ("per16_cross_boundary", 16, 256, 40, 15, 33, -1, (0, 3 * 256)),
            ("per16_exact_block", 16, 256, 40, 16, 32, -1, (1 * 256, 1 * 256)),
            ("per16_clamp_nonmult_cap", 16, 256, 35, 32, 99, -1, (2 * 256, 1 * 256)),
            ("per16_ahead_boundary", 16, 256, 40, 16, 16, 16, (1 * 256, 1 * 256)),
        )
        for name, per, eb, cap, pf, pt, ap, want in range_table:
            with self.subTest(case=name):
                got = compute_plane_byte_range(per, eb, cap, pf, pt, ahead_pos=ap, include_ahead=True)
                self.assertEqual(got, want)

        # Full 10-plane byte-buffer roundtrip simulation: e1 -> e_dr0 -> mutate rows [10..17] + ahead_pos=17 -> e1
        cap_rows = 35  # non-multiple of idx_block=16 to exercise max_blk ceil!
        plane_specs = {
            "k_codes": (32, 1),
            "k_scales": (8, 1),
            "v_codes": (32, 1),
            "v_scales": (8, 1),
            "keys": (64, 1),
            "vals": (64, 1),
            "k_q4": (24, 1),
            "v_q4": (24, 1),
            "idx_pool": (48, 16),
            "idx_raw_ring": (128, 0),
        }

        def make_state(seed: int, pos: int, ahead: int) -> SimBlk40State:
            planes = {}
            for idx_p, (name, (eb, per)) in enumerate(plane_specs.items()):
                units = 1 if per == 0 else (cap_rows if per == 1 else (cap_rows + per - 1) // per)
                buf = bytearray(((seed * 31 + idx_p * 7 + j) & 0xFF) for j in range(units * eb))
                planes[name] = buf
            return SimBlk40State(
                pos=pos,
                ahead_pos=ahead,
                ahead_tok=100 + seed,
                hn0=bytearray(((seed * 17 + j) & 0xFF) for j in range(64)),
                planes=planes,
                meta=dict(plane_specs),
                cap_rows=cap_rows,
            )

        e1 = make_state(seed=1, pos=10, ahead=-1)
        dr0 = make_state(seed=2, pos=0, ahead=-1)
        # Entry sync: e1 -> dr0 [0, 10)
        simulate_blk40_sync(e1, dr0, 0, 10)
        self.assertEqual(dr0.hn0, e1.hn0)
        self.assertEqual(dr0.planes["idx_raw_ring"], e1.planes["idx_raw_ring"])
        for pname, (eb, per) in plane_specs.items():
            if per == 1:
                self.assertEqual(dr0.planes[pname][: 10 * eb], e1.planes[pname][: 10 * eb])

        # Mutate dr0 rows [10..17] (pos advances to 17, ahead_pos=17 pre-populated in row 17!)
        dr0.pos = 17
        dr0.ahead_pos = 17
        dr0.ahead_tok = 999
        dr0.hn0[:] = bytes([0xA5] * 64)
        dr0.planes["idx_raw_ring"][:] = bytes([0x5A] * 128)
        for pname, (eb, per) in plane_specs.items():
            if per == 1:
                for r in range(10, 18):
                    dr0.planes[pname][r * eb : (r + 1) * eb] = bytes([(0xC0 + r) & 0xFF] * eb)
            elif per == 16:
                # rows 10..17 touch blocks 0 and 1!
                for b in (0, 1):
                    dr0.planes[pname][b * eb : (b + 1) * eb] = bytes([(0xE0 + b) & 0xFF] * eb)

        # Clean exit sync: dr0 -> e1 with pos_from=10, pos_to=17 (ahead_pos=17 automatically included!)
        e1_clean = make_state(seed=1, pos=10, ahead=-1)
        simulate_blk40_sync(dr0, e1_clean, 10, 17)
        self.assertEqual(e1_clean.hn0, dr0.hn0)
        self.assertEqual(e1_clean.planes["idx_raw_ring"], dr0.planes["idx_raw_ring"])
        self.assertEqual(e1_clean.planes["idx_pool"][: 2 * 48], dr0.planes["idx_pool"][: 2 * 48])
        for pname, (eb, per) in plane_specs.items():
            if per == 1:
                # Rows [0..10) untouched, rows [10..18) including ahead_pos=17 exact match!
                self.assertEqual(e1_clean.planes[pname][: 10 * eb], e1.planes[pname][: 10 * eb])
                self.assertEqual(e1_clean.planes[pname][10 * eb : 18 * eb], dr0.planes[pname][10 * eb : 18 * eb])

        # Counterexample 1: floor division on per=16 misses tail block 1 (rows 16..17)!
        e1_floor = make_state(seed=1, pos=10, ahead=-1)
        simulate_blk40_sync(dr0, e1_floor, 10, 17, buggy_floor=True)
        self.assertNotEqual(e1_floor.planes["idx_pool"][48 : 2 * 48], dr0.planes["idx_pool"][48 : 2 * 48])

        # Counterexample 2: slicing per==0 (idx_raw_ring) corrupts ring tail bytes!
        e1_ring = make_state(seed=1, pos=10, ahead=-1)
        simulate_blk40_sync(dr0, e1_ring, 10, 17, buggy_per0_slice=True)
        self.assertNotEqual(e1_ring.planes["idx_raw_ring"], dr0.planes["idx_raw_ring"])

        # Counterexample 3: missing max_blk clamp raises OOB on non-multiple cap_rows!
        e1_oob = make_state(seed=1, pos=10, ahead=-1)
        with self.assertRaises(IndexError):
            simulate_blk40_sync(dr0, e1_oob, 32, 50, buggy_no_maxblk=True)

        # Counterexample 4: dropping ahead_pos=17 leaves row 17 stale while e1_bad.ahead_pos == 17!
        e1_drop = make_state(seed=1, pos=10, ahead=-1)
        simulate_blk40_sync(dr0, e1_drop, 10, 17, buggy_drop_ahead=True)
        self.assertEqual(e1_drop.ahead_pos, 17)
        self.assertNotEqual(e1_drop.planes["k_codes"][17 * 32 : 18 * 32], dr0.planes["k_codes"][17 * 32 : 18 * 32])

    # ---- R5: Tik-Tok overlap, slot isolation & drain contract ----
    def test_r5_live_tiktok_overlap_and_slot_isolation(self) -> None:
        errs = audit_r5_tiktok_overlap_and_isolation(self.seams, self.hip)
        self.assertEqual(errs, [], "R5 overlap/isolation failures:\n" + "\n".join(errs))

    # ---- R5 Adversarial Edge Sync Invariants (BUG-2 & BUG-3 detector) ----
    def test_r5_live_tiktok_edge_sync_invariants(self) -> None:
        errs = audit_r5_tiktok_edge_sync_invariants(self.seams)
        self.assertEqual(errs, [], "R5 edge-sync invariant failures:\n" + "\n".join(errs))

    # ---- R5 Pure-Python CCT Sequence-Conservation Simulator + 4 Counterexamples ----
    def test_r5_oracle_seq_conservation_and_counterexamples(self) -> None:
        clean_scenarios = (
            ("steady_mixed_hits_misses", [[BeatSpec(2, True), BeatSpec(1, False), BeatSpec(2, True), BeatSpec(1, False, want_next=False)]]),
            ("early_eos_beat0", [[BeatSpec(1, False, want_next=False)]]),
            ("multi_burst_reuse", [
                [BeatSpec(2, True), BeatSpec(2, True), BeatSpec(1, False, want_next=False)],
                [BeatSpec(1, False), BeatSpec(2, True, stage0_ok=False)],
                [BeatSpec(2, True), BeatSpec(1, False, want_next=False)],
            ]),
            ("drw2_hit_then_stage0_break", [[BeatSpec(2, True), BeatSpec(2, True, stage0_ok=False)]]),
            ("max_new_minus_1_no_dr_tail", [[BeatSpec(1, False, want_next=True, has_dr=False), BeatSpec(1, False, want_next=False)]]),
        )
        for name, bursts in clean_scenarios:
            with self.subTest(scenario=name):
                res = simulate_tiktok_gpu0_draft(bursts)
                self.assertEqual(res.violations, [], f"{name} violations: {res.violations}")
                self.assertEqual(res.tx, res.rx)
                self.assertEqual(res.dma_armed, [False, False])
                self.assertEqual(res.dr0_drw2_dirty, [False, False])

        # Prime early exit clean scenario
        res_prime = simulate_tiktok_gpu0_draft([[]], prime_stage0_s1_fail=True)
        self.assertEqual(res_prime.violations, [])
        self.assertEqual(res_prime.tx, res_prime.rx)

        # 4 Fault Counterexamples (distinct witnesses)
        fault_cases = (
            ("F1_skip_final_recv_deadlocks_next_burst", [[BeatSpec(1, False, want_next=False)], [BeatSpec(1, False, want_next=False)]], {"fault_skip_final_recv": True}, "SIM_BURST_ENTRY_DESYNC"),
            ("F2_stage1_after_wait_dr_no_overlap", [[BeatSpec(2, True), BeatSpec(1, False, want_next=False)]], {"fault_no_overlap_order": True}, "SIM_NO_OVERLAP"),
            ("F3_no_dr_tail_skips_ev_dr0_inbox_race", [[BeatSpec(1, False, want_next=True, has_dr=False), BeatSpec(1, False, want_next=False)]], {"fault_skip_ev_dr0_on_no_dr": True}, "SIM_INBOX0_OVERWRITE_RACE"),
            ("F4_drop_ahead_kv_on_stage0_break", [[BeatSpec(2, True, stage0_ok=False)]], {"fault_drop_ahead_kv_on_sync": True}, "SIM_AHEAD_KV_MISSING"),
            ("F5_unserialized_exit_keep0", [[BeatSpec(1, False, want_next=False)]], {"fault_unserialized_exit_keep0": True}, "SIM_UNSERIALIZED_EXIT_KEEP0"),
        )
        for name, bursts, kwargs, want_prefix in fault_cases:
            with self.subTest(counterexample=name):
                res = simulate_tiktok_gpu0_draft(bursts, **kwargs)
                self.assertTrue(
                    any(v.startswith(want_prefix) for v in res.violations),
                    f"{name}: expected prefix {want_prefix!r}, got {res.violations}",
                )

    # ---- R6 Meta-QA: 2 Stylistically Distinct Goldens -> 0% False Positives ----
    def test_r6_meta_qa_two_goldens_zero_false_positives(self) -> None:
        goldens = (
            ("GoldenA_canonical", GOLDEN_A_HPP, GOLDEN_A_HIP, GOLDEN_A_SEAMS),
            ("GoldenB_alt_idioms", *build_golden_b()),
        )
        for name, g_hpp, g_hip, g_seams in goldens:
            with self.subTest(golden=name):
                errs = run_all_audits(g_hpp, g_hip, g_seams)
                self.assertEqual(errs, [], f"{name} false positives:\n" + "\n".join(errs))
                probe_errs = run_r1_cpp_env_probe(g_hip)
                self.assertEqual(probe_errs, [], f"{name} C++17 probe false positives:\n" + "\n".join(probe_errs))

    # ---- R6 Meta-QA: 15 Surgical Single-Fault Mutants -> 100% Kill Rate ----
    def test_r6_meta_qa_fifteen_mutants_100pct_kill(self) -> None:
        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 15)
        for m in mutants:
            with self.subTest(mutant=m.mid, req=m.req):
                mh, mp, ms = m.mutate(GOLDEN_A_HPP, GOLDEN_A_HIP, GOLDEN_A_SEAMS)
                errs = run_all_audits(mh, mp, ms)
                self.assertTrue(
                    any(e.startswith(m.expect_prefix) for e in errs),
                    f"Mutant {m.mid} survived! Expected prefix {m.expect_prefix!r}, got: {errs}",
                )
                if m.run_cpp_probe:
                    p_errs = run_r1_cpp_env_probe(mp)
                    self.assertTrue(
                        any(e.startswith("R1_PROBE_NO_ABORT") for e in p_errs),
                        f"Mutant {m.mid} survived C++17 probe! Got: {p_errs}",
                    )


if __name__ == "__main__":
    unittest.main()
