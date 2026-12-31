#!/usr/bin/env python3
"""Adversarial QA verification suite for Wave X41-D (`features/grouped-moe/src/seams.cpp`).

Covers three tightly scoped contracts in `seams.cpp` via Constrained Combinatorial Testing (CCT)
and Algorithm G axis coordinates, compiling live-extracted C++20 slices under UBSan:

  Ordered Requirements (N = 6):
    R1: `musa_u3_experts_auto_enabled()` fail-closed env parser + `musa_gguf_type_bpw_le_3p5(uint32_t)`
        exact integer arithmetic (`b > 0 && v > 0 && b * 16u <= size_t(v) * 7u`) against live
        `strata::quant::type_info` and synthetic precision counterexamples.
    R2: `musa_fill_expert_cache` per-layer `bpw <= 3.5` conservative AND (`gu_type && u_type && d_type`),
        `blk.40` U4 lock under `auto`, preservation of legacy `u3_experts_on` / `u3_experts_main_only`
        IIFE lambdas (Chesterton's fences for `k` / `cdm15d` / `m10b1`), disjoint masks, and adaptive trim.
    R3: `sym_pp_draft_rows2_2step_dev_embed_argmax` (`DRW2_M2`) single-graph contract: unique `wkey`,
        fail-closed guards (`step_cap >= 3`, `image_at`, `turns(..., 4)`, `room`, `window`), 3-row
        `cur_` + 6-item `at_` staging, `hn_ + dh` 3-row concat, `block_rows(pos_keep1, 2)`,
        2-row pointer shift (`at_+4, r_+2*dh, xn_+2*e_row, gr_inj_attn_+2*hc`), `block_attend(pos_next, 1)`,
        `own = hn_ + 5*dh`, pointer restore before `sym_pp_exec_draft_step1_in_graph(..., src_at_row=2)`.
    R4: `musa_sym_pp_bgen_mtp_tiktok` B=2 `wlen >= 2` DRW2/DRW2S2/DRW2_M2 state-machine invariants and
        two hidden-pitfall guards:
          - Pitfall #1: partial truncation (`kept_cur < wlen`) MUST execute `on_keep_truncate` once and
            make `e1->state_ <- snap1 + (kept_cur - 1) * rec_n_` visible on `st1` before `stage1(nxt)`
            (causal `st1_copy` + `ev_post_copy1` join or direct `st1` copy); `use_pingpong && kept < wlen`
            MUST NEVER skip `parity1` flip.
          - Pitfall #2: `drw2_kept` tracks `kept_cur` (`2` or `3`) and both early-exit paths restore
            `e1->hn_[0]` from `e1->hn_ + size_t(drw2_kept) * hc_dim_` (NEVER hardcoded `2u`).
    R5: `lin_raw` `g_pending_ph128` Poka-Yoke fail-closed: unconditionally clears `g_pending_ph128`;
        if `p.expected_x == x && p.stream == e->st_` matches, any guard rejection or backend `false`
        MUST print diagnostics to `stderr` and `std::abort()` (no silent read of stale `e->att_`);
        mismatched `expected_x` or `stream` MUST clear cleanly without aborting.
    R6: Adversarial single-fault static + live-compiled dynamic mutation kill matrix (16 mutants).

Pure local CPU + `g++ -std=c++20` (UBSan); zero GPU required.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS_PATH = ROOT / "features/grouped-moe/src/seams.cpp"
QUANT_INCLUDE = ROOT / "third_party/upstream/engine/include"
QUANT_SRC_DIR = ROOT / "third_party/upstream/engine/src/quant"
QUANT_TYPES_CPP = QUANT_SRC_DIR / "types.cpp"

LEGACY_WKEYS = {0x44525732, 0x44525733, 0x44524632, 0x44524633}


# =============================================================================
# C++ Lexer-Aware Extraction Utilities (DRY, comment/string safe)
# =============================================================================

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


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    assert 0 <= open_idx < len(src) and src[open_idx] == open_ch
    depth = 0
    i, n = open_idx, len(src)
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
                i += 1
            i += 2
            continue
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


def extract_function(src: str, name: str, ret_pat: str = r"(?:static\s+|inline\s+|constexpr\s+)*(?:bool|void|int|size_t)") -> Optional[str]:
    pat = re.compile(
        rf"(?:^|\n)([ \t]*{ret_pat}\s+{re.escape(name)}\s*\()",
        re.M,
    )
    for m in pat.finditer(src):
        start = m.start(1)
        lp = src.find("(", m.start(1))
        rp = find_matching_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        hm = re.match(r"[\s\w:()]*\{", tail)
        if not hm:
            continue
        lb = rp + 1 + hm.end() - 1
        rb = find_matching_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        return src[start : rb + 1]
    return None


def extract_named_brace_block(src: str, anchor_pat: str) -> Optional[str]:
    m = re.search(anchor_pat, src, flags=re.S)
    if not m:
        return None
    lb = src.find("{", m.end() - 1)
    if lb < 0:
        return None
    rb = find_matching_delim(src, lb, "{", "}")
    if rb < 0:
        return None
    return src[m.start() : rb + 1]


def extract_fill_expert_cache(src: str) -> Optional[str]:
    return extract_function(src, "musa_fill_expert_cache", ret_pat=r"(?:static\s+|inline\s+)*void")


def extract_fill_plan_section(src: str) -> Optional[str]:
    fn = extract_fill_expert_cache(src)
    if not fn:
        return None
    start = fn.find("static const bool u3_experts_on")
    if start < 0:
        return None
    end_marker = "layer_mask = u3_mask | u4_mask;"
    end = fn.find(end_marker, start)
    if end < 0:
        return None
    return fn[start : end + len(end_marker)]


def extract_lin_raw_ph128_block(src: str) -> Optional[str]:
    idx = src.find("if (g_pending_ph128.valid)")
    if idx < 0:
        return None
    lb = src.find("{", idx)
    if lb < 0:
        return None
    rb = find_matching_delim(src, lb, "{", "}")
    if rb < 0:
        return None
    return src[idx : rb + 1]


def extract_tiktok_n2_body(src: str) -> Optional[Tuple[str, str]]:
    """Extract (outer_drw2_helpers, n2_drw2_to_swap_body) from `musa_sym_pp_bgen_mtp_tiktok`."""
    fn = extract_function(src, "musa_sym_pp_bgen_mtp_tiktok", ret_pat=r"(?:static\s+|inline\s+)*bool")
    if not fn:
        return None
    m_n2 = re.search(r"else\s+if\s*\(\s*N\s*==\s*2\s*\)\s*\{", fn)
    if not m_n2:
        return None
    n2_lb = m_n2.end() - 1
    n2_rb = find_matching_delim(fn, n2_lb, "{", "}")
    if n2_rb < 0:
        return None
    n2_block = fn[n2_lb + 1 : n2_rb]

    # Collect any helper lambdas declared inside tiktok before `else if (N == 2)` that mention drw2/trunc.
    pre_n2 = fn[: m_n2.start()]
    helpers: List[str] = []
    lam_pat = re.compile(r"auto\s+(\w*(?:drw2|trunc)\w*)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^{\n]+)?\{")
    for lm in lam_pat.finditer(pre_n2):
        lb = lm.end() - 1
        rb = find_matching_delim(pre_n2, lb, "{", "}")
        if rb >= 0:
            end_semi = pre_n2.find(";", rb)
            if end_semi >= 0:
                helpers.append(pre_n2[lm.start() : end_semi + 1])

    # Slice inside `else if (N == 2)` from right after `sym_lmhead_launch_gpu0` guard through `std::swap(mb_cur, mb_nxt);`
    m_start = re.search(r"sym_lmhead_launch_gpu0\s*\([^;]*;\s*\}", n2_block, flags=re.S)
    if not m_start:
        return None
    m_end = re.search(r"std::swap\s*\(\s*mb_cur\s*,\s*mb_nxt\s*\)\s*;", n2_block[m_start.end() :])
    if not m_end:
        return None
    body = n2_block[m_start.end() : m_start.end() + m_end.end()]
    return ("\n".join(helpers), body)


def extract_drw2_m2_helpers(src: str, fn_code: str) -> str:
    """Pull any local static helper called by `sym_pp_draft_rows2_2step_dev_embed_argmax`."""
    extra: List[str] = []
    seen = {"sym_pp_draft_rows2_2step_dev_embed_argmax", "sym_pp_exec_draft_step1_in_graph",
            "sym_pp_exec_b2_hybrid_step_in_graph", "sym_pp_exec_graph", "sym_pp_ensure_b2_hybrid_tok_table",
            "sym_pp_dev_embed_ensure", "sym_pp_host_at"}
    for m in re.finditer(r"\b(sym_pp_draft_rows\w*)\s*(?:<[^>]*>)?\s*\(", fn_code):
        cal = m.group(1)
        if cal in seen:
            continue
        seen.add(cal)
        c = extract_function(src, cal, ret_pat=r"(?:template\s*<[^>]+>\s*)?(?:static\s+|inline\s+)*(?:bool|void)")
        if c:
            extra.append(c)
    return "\n".join(extra)


def compile_cpp(tmp_dir: Path, name: str, code: str, extra_srcs: Sequence[Path] = (),
                extra_includes: Sequence[Path] = ()) -> Path:
    src_path = tmp_dir / f"{name}.cpp"
    exe_path = tmp_dir / name
    src_path.write_text(code, encoding="utf-8")
    cmd = [
        "g++", "-std=c++20", "-O1", "-g",
        "-fsanitize=undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-unused-variable",
        "-Wno-unused-function", "-Wno-unused-but-set-variable",
    ]
    for inc in extra_includes:
        cmd.extend(["-I", str(inc)])
    cmd.append(str(src_path))
    for s in extra_srcs:
        cmd.append(str(s))
    cmd.extend(["-o", str(exe_path)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"C++20 UBSan compile failed for {name}:\nCMD: {' '.join(cmd)}\n"
            f"STDERR:\n{res.stderr[:2400]}\nSTDOUT:\n{res.stdout[:800]}"
        )
    return exe_path


# =============================================================================
# Static Audit Engine (reusable by both live test and static mutation matrix)
# =============================================================================

def audit_static_contract(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)

    def add(rule: str, msg: str) -> None:
        errs.append(f"{rule}: {msg}")

    # ---- R1 & R2: U3_EXPERTS=auto + legacy Chesterton's fences ----
    bpw_fn = extract_function(clean, "musa_gguf_type_bpw_le_3p5")
    if bpw_fn is None:
        add("R1_BPW_FN_MISSING", "Missing `musa_gguf_type_bpw_le_3p5(uint32_t)`")
    else:
        if "type_block_bytes" not in bpw_fn or "type_block_values" not in bpw_fn:
            add("R1_BPW_FN_TABLE", "`musa_gguf_type_bpw_le_3p5` must query `type_block_bytes` and `type_block_values`")
        if re.search(r"\b3\.5[fF]?\b|\bfloat\b|\bdouble\b", bpw_fn):
            add("R1_BPW_NO_FLOAT", "`musa_gguf_type_bpw_le_3p5` must use exact integer arithmetic, not float/double")

    auto_fn = extract_function(clean, "musa_u3_experts_auto_enabled")
    if auto_fn is None:
        add("R1_AUTO_ENV_MISSING", "Missing `musa_u3_experts_auto_enabled()`")
    else:
        if '"HERD_MUSA_U3_EXPERTS"' not in auto_fn:
            add("R1_AUTO_ENV_NAME", "`musa_u3_experts_auto_enabled` must read `HERD_MUSA_U3_EXPERTS`")
        if "abort(" not in auto_fn or "stderr" not in auto_fn:
            add("R1_AUTO_ENV_FAILCLOSED", "`musa_u3_experts_auto_enabled` must print to stderr and std::abort() on invalid values")

    plan_sec = extract_fill_plan_section(clean)
    if plan_sec is None:
        add("R2_FILL_PLAN_MISSING", "Could not locate `musa_fill_expert_cache` plan section")
    else:
        # Legacy Chesterton's fences (musa_wave_k / cdm15d / m10b1)
        m_on = re.search(r"static\s+const\s+bool\s+u3_experts_on\s*=\s*\[\]\s*\{(.*?)\}\s*\(\s*\)\s*;", plan_sec, flags=re.S)
        if not m_on:
            add("R2_LEGACY_U3_ON_LOCK", "Legacy IIFE `u3_experts_on` must stay intact")
        else:
            lam = m_on.group(1)
            if re.search(r"!\s*\(\s*v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'0'\s*\)", lam):
                add("R2_LEGACY_U3_ON_DEFAULT_OFF", "`u3_experts_on` must remain default OFF")
            if not re.search(r"v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'1'", lam):
                add("R2_LEGACY_U3_ON_OPTIN", "`u3_experts_on` must preserve `v[0] == '1'`")

        m_main = re.search(r"static\s+const\s+bool\s+u3_experts_main_only\s*=\s*\[\]\s*\{(.*?)\}\s*\(\s*\)\s*;", plan_sec, flags=re.S)
        if not m_main:
            add("R2_LEGACY_U3_MAIN_LOCK", "Legacy IIFE `u3_experts_main_only` must stay intact")
        else:
            mlam = m_main.group(1)
            if not re.search(r'(?:std::)?strcmp\s*\(\s*v\s*,\s*"main"\s*\)\s*==\s*0', mlam):
                add("R2_LEGACY_U3_MAIN_EXACT", "`u3_experts_main_only` must preserve exact `strcmp(v, \"main\") == 0`")

        if "musa_u3_experts_auto_enabled()" not in plan_sec:
            add("R2_AUTO_WIRING", "`musa_fill_expert_cache` must invoke `musa_u3_experts_auto_enabled()`")

        for field in ("L.gu_type", "L.u_type", "L.d_type"):
            if not re.search(rf"musa_gguf_type_bpw_le_3p5\s*\(\s*{re.escape(field)}\s*\)", plan_sec):
                add("R2_CONSERVATIVE_AND", f"Per-layer auto check must test `musa_gguf_type_bpw_le_3p5({field})`")

        # Confirm `u3_experts_auto` is strictly gated by `il < e->n_layer_` (blk.40 locked U4)
        want_m = re.search(r"const\s+bool\s+want_u3\s*=\s*(.*?);", plan_sec, flags=re.S)
        if not want_m:
            add("R2_WANT_U3_MISSING", "Missing `const bool want_u3 = ...;` in `musa_fill_expert_cache`")
        else:
            wexpr = re.sub(r"\s+", " ", want_m.group(1))
            if "u3_experts_auto" not in wexpr:
                add("R2_WANT_U3_AUTO", "`want_u3` must incorporate `u3_experts_auto`")
            if not re.search(r"u3_experts_auto[^;]*&&\s*il\s*<\s*e->n_layer_|il\s*<\s*e->n_layer_[^;]*u3_experts_auto", wexpr):
                add("R2_BLK40_U4_LOCK", "`u3_experts_auto` in `want_u3` must be gated by `il < e->n_layer_` so blk.40 stays U4")
            # Reject sloppy `u3_experts_on || u3_experts_auto || ...` outside `il < e->n_layer_`
            if re.search(r"u3_experts_on\s*\|\|\s*(?:\(\s*)?u3_experts_auto\s*(?:&&\s*layer_low_bpw\s*)?\)?\s*\|\|", wexpr):
                add("R2_BLK40_U4_LOCK", "`u3_experts_auto` leaked outside `il < e->n_layer_` parentheses")

    # ---- R3: sym_pp_draft_rows2_2step_dev_embed_argmax (DRW2_M2) ----
    m2_fn = extract_function(clean, "sym_pp_draft_rows2_2step_dev_embed_argmax")
    if m2_fn is None:
        add("R3_DRW2_M2_MISSING", "Missing `sym_pp_draft_rows2_2step_dev_embed_argmax`")
    else:
        m2_all = m2_fn + "\n" + extract_drw2_m2_helpers(clean, m2_fn)
        wkey_tags = [int(x, 16) for x in re.findall(r"wkey\.push_back\s*\(\s*(0x[0-9a-fA-F]+)\s*\)", m2_all)]
        if not wkey_tags:
            add("R3_DRW2_M2_WKEY", "`DRW2_M2` must push a dedicated hex graph tag into `wkey`")
        elif any(tag in LEGACY_WKEYS for tag in wkey_tags):
            add("R3_DRW2_M2_WKEY_COLLISION", f"`DRW2_M2` wkey tag collides with legacy DRW2/DRW3/DRF2/DRF3 tags: {[hex(t) for t in wkey_tags]}")
        if not re.search(r"sym_pp_exec_draft_step1_in_graph\s*\([^;]*,\s*2\s*,", m2_all, flags=re.S):
            add("R3_DRW2_M2_SRC_AT_ROW2", "`DRW2_M2` must chain `sym_pp_exec_draft_step1_in_graph` with `src_at_row = 2`")
        if not re.search(r"block_rows\s*\(\s*pos_keep1?\s*,\s*2\s*\)", m2_all):
            add("R3_DRW2_M2_BLOCK_ROWS2", "`DRW2_M2` must commit 2 rows via `e->block_rows(pos_keep1, 2)`")

    # ---- R4: tiktok N==2 wlen>=2 unlocking + hidden pitfalls ----
    n2_ext = extract_tiktok_n2_body(clean)
    if n2_ext is None:
        add("R4_TIKTOK_N2_MISSING", "Could not extract `else if (N == 2)` block from `musa_sym_pp_bgen_mtp_tiktok`")
    else:
        n2_helpers, n2_body = n2_ext
        n2_full = n2_helpers + "\n" + n2_body
        if "sym_pp_draft_rows2_2step_dev_embed_argmax" not in n2_full:
            add("R4_DRW2_M2_CALL_MISSING", "`else if (N == 2)` must wire `sym_pp_draft_rows2_2step_dev_embed_argmax` for `kept_cur == 3`")
        for sym in ("try_hyb_drw2", "try_drw2", "try_drw2s2"):
            sm = re.search(rf"const\s+bool\s+{sym}\s*=\s*(.*?);", n2_body, flags=re.S)
            if not sm:
                add("R4_TRY_FLAG_MISSING", f"Missing `{sym}` in `else if (N == 2)`")
            else:
                expr = re.sub(r"\s+", " ", sm.group(1))
                if re.search(r"kept_cur\s*==\s*2\s*&&\s*S\s*\[\s*size_t\s*\(\s*cur\s*\)\s*\]\.wlen\s*==\s*2", expr):
                    add("R4_HARD_WLEN2_LOCK", f"`{sym}` still hard-locks `wlen == 2`, breaking `wlen >= 3`")
        if "drw2_kept" not in n2_body:
            add("R4_DRW2_KEPT_MISSING", "Missing `int drw2_kept` tracker in `else if (N == 2)`")
        # Both early-exit `if (drw2_ok ...)` blocks must restore from `drw2_kept * hc_dim_`
        # (any `2u *` literal for legacy test compatibility MUST be guarded by `if (drw2_kept == 2)`).
        ee_blocks: List[str] = []
        for m_ee in re.finditer(r"if\s*\(\s*drw2_ok\b[^)]*\)\s*\{", n2_body):
            lb = m_ee.end() - 1
            rb = find_matching_delim(n2_body, lb, "{", "}")
            if rb >= 0:
                blk = n2_body[m_ee.start() : rb + 1]
                if "copy2(" in blk and "e1->hn_" in blk:
                    ee_blocks.append(blk)
        if len(ee_blocks) < 2:
            add("R4_EARLY_EXIT_COPY2_MISSING", f"Expected 2 early-exit `if (drw2_ok...) {{ ... copy2(e1->hn_ + ...) }}` blocks, found {len(ee_blocks)}")
        else:
            for idx_c, blk in enumerate(ee_blocks):
                has_kept_copy = bool(re.search(r"copy2\s*\(\s*e1->hn_\s*\+[^,]*\bdrw2_kept\b[^,]*,\s*e1->hn_", blk))
                has_2u_copy = bool(re.search(r"copy2\s*\(\s*e1->hn_\s*\+\s*2[uU]?\s*\*", blk))
                has_kept2_guard = bool(re.search(r"if\s*\(\s*drw2_kept\s*==\s*2\s*\)", blk))
                if not has_kept_copy:
                    add("R4_EARLY_EXIT_HARDCODED_2U", f"Early-exit block #{idx_c} missing `drw2_kept`-indexed copy2")
                elif has_2u_copy and not has_kept2_guard:
                    add("R4_EARLY_EXIT_HARDCODED_2U", f"Early-exit block #{idx_c} has unguarded `2u *` copy2")
        if "on_keep_truncate" not in n2_full:
            add("R4_TRUNCATE_HOOK_MISSING", "`else if (N == 2)` DRW2 path must invoke `on_keep_truncate` on partial truncation (`kept_cur < wlen`)")

    # ---- R5: lin_raw g_pending_ph128 Poka-Yoke fail-closed ----
    ph_blk = extract_lin_raw_ph128_block(clean)
    if ph_blk is None:
        add("R5_PH128_BLOCK_MISSING", "Missing `if (g_pending_ph128.valid)` block in `lin_raw`")
    else:
        if "clear_pending_ph128()" not in ph_blk:
            add("R5_PH128_CLEAR", "`if (g_pending_ph128.valid)` must unconditionally call `clear_pending_ph128()`")
        if "abort(" not in ph_blk or "stderr" not in ph_blk:
            add("R5_PH128_ABORT", "`g_pending_ph128` matched `(expected_x == x && stream == e->st_)` rejection must print stderr + std::abort()")

    return errs


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveX41U3AutoAndB2Wlen3(unittest.TestCase):
    seams_src: str = ""
    tmp_ctx: Optional[tempfile.TemporaryDirectory] = None
    tmp_dir: Optional[Path] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")
        cls.tmp_ctx = tempfile.TemporaryDirectory(prefix="wave_x41_d_qa_")
        cls.tmp_dir = Path(cls.tmp_ctx.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmp_ctx is not None:
            cls.tmp_ctx.cleanup()

    # -------------------------------------------------------------------------
    # [R1, R2, R3, R4, R5] Static Structural Contract & Legacy Fence Audit
    # -------------------------------------------------------------------------
    def test_r0_static_contract_and_legacy_fences(self) -> None:
        errs = audit_static_contract(self.seams_src)
        self.assertEqual(errs, [], "Static contract violations:\n  " + "\n  ".join(errs))

    # -------------------------------------------------------------------------
    # [R1] HERD_MUSA_U3_EXPERTS Env CCT + Live `strata::quant::type_info` BPW
    # -------------------------------------------------------------------------
    def _compile_r1_env_and_bpw_harness(self, src_override: str, tag: str) -> Path:
        clean = strip_cpp_comments(src_override)
        bpw_fn = extract_function(clean, "musa_gguf_type_bpw_le_3p5")
        auto_fn = extract_function(clean, "musa_u3_experts_auto_enabled")
        self.assertIsNotNone(bpw_fn, "Missing `musa_gguf_type_bpw_le_3p5` in seams.cpp")
        self.assertIsNotNone(auto_fn, "Missing `musa_u3_experts_auto_enabled` in seams.cpp")

        code = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/quant/types.hpp"

static bool g_use_synth = false;
static size_t g_synth_b = 0;
static int g_synth_v = 0;

namespace strata::poly {{
inline size_t type_block_bytes(uint32_t tp) {{
    if (g_use_synth) return g_synth_b;
    const strata::quant::TypeInfo* t = strata::quant::type_info((int)tp);
    return t ? t->bytes : 0;
}}
inline int type_block_values(uint32_t tp) {{
    if (g_use_synth) return g_synth_v;
    const strata::quant::TypeInfo* t = strata::quant::type_info((int)tp);
    return t ? t->blck : 0;
}}
}}  // namespace strata::poly

using strata::poly::type_block_bytes;
using strata::poly::type_block_values;

{bpw_fn}

{auto_fn}

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "env") == 0) {{
        const bool v = musa_u3_experts_auto_enabled();
        std::printf("%d\\n", v ? 1 : 0);
        return 0;
    }}
    if (std::strcmp(argv[1], "bpw_table") == 0) {{
        // Exhaustive check over every id 0..200 + extreme unknown ids against exact formula
        const uint32_t extras[] = {{255u, 9999u, 0x7fffffffu, 0xffffffffu}};
        auto verify_id = [](uint32_t id) -> int {{
            const strata::quant::TypeInfo* ti = strata::quant::type_info((int)id);
            const bool ref = (ti != nullptr && ti->bytes > 0 && ti->blck > 0 &&
                              (ti->bytes * 16u) <= (size_t(ti->blck) * 7u));
            const bool got = musa_gguf_type_bpw_le_3p5(id);
            if (got != ref) {{
                std::fprintf(stderr, "BPW_MISMATCH id=%u name=%s got=%d ref=%d\\n",
                             id, ti ? ti->name : "<null>", int(got), int(ref));
                return 1;
            }}
            return 0;
        }};
        for (uint32_t id = 0; id <= 200; ++id) {{
            if (verify_id(id) != 0) return 1;
        }}
        for (uint32_t id : extras) {{
            if (verify_id(id) != 0) return 1;
        }}
        // Explicit spot assertions on boundary GGUF types (catches double-faults)
        const uint32_t must_true[] = {{
            uint32_t(strata::quant::Type::IQ1_S),
            uint32_t(strata::quant::Type::IQ1_M),
            uint32_t(strata::quant::Type::IQ2_XXS),
            uint32_t(strata::quant::Type::Q2_0),
            uint32_t(strata::quant::Type::IQ2_XS),
            uint32_t(strata::quant::Type::IQ2_S),
            uint32_t(strata::quant::Type::Q2_K),
            uint32_t(strata::quant::Type::IQ3_XXS),
            uint32_t(strata::quant::Type::IQ3_S),
            uint32_t(strata::quant::Type::Q3_K),
            uint32_t(strata::quant::Type::Q1_0),
        }};
        const uint32_t must_false[] = {{
            uint32_t(strata::quant::Type::IQ4_XS),
            uint32_t(strata::quant::Type::IQ4_NL),
            uint32_t(strata::quant::Type::Q4_0),
            uint32_t(strata::quant::Type::Q4_1),
            uint32_t(strata::quant::Type::Q4_K),
            uint32_t(strata::quant::Type::Q5_0),
            uint32_t(strata::quant::Type::Q5_1),
            uint32_t(strata::quant::Type::Q5_K),
            uint32_t(strata::quant::Type::Q6_K),
            uint32_t(strata::quant::Type::Q8_0),
            uint32_t(strata::quant::Type::Q8_1),
            uint32_t(strata::quant::Type::Q8_K),
            uint32_t(strata::quant::Type::F32),
            uint32_t(strata::quant::Type::F16),
            uint32_t(strata::quant::Type::BF16),
            uint32_t(strata::quant::Type::MXFP4),
            uint32_t(strata::quant::Type::NVFP4),
            9999u,
        }};
        for (uint32_t id : must_true) {{
            if (!musa_gguf_type_bpw_le_3p5(id)) {{
                std::fprintf(stderr, "MUST_TRUE_FAILED id=%u\\n", id);
                return 1;
            }}
        }}
        for (uint32_t id : must_false) {{
            if (musa_gguf_type_bpw_le_3p5(id)) {{
                std::fprintf(stderr, "MUST_FALSE_FAILED id=%u\\n", id);
                return 1;
            }}
        }}
        // Synthetic precision & degenerate counterexamples:
        // (70000001, 160000000) is 3.50000005 bpw -> float(b)*8/float(v) rounds to 3.5f (BUG!)
        // while exact integer b*16 <= v*7 cleanly returns false!
        struct SynthCase {{ size_t b; int v; bool exp; const char* lbl; }};
        const SynthCase synth[] = {{
            {{7u, 16, true, "exact_3p5"}},
            {{7u, 15, false, "just_above_3p5_small"}},
            {{112u, 256, true, "exact_3p5_k256"}},
            {{113u, 256, false, "above_3p5_k256"}},
            {{70000001u, 160000000, false, "fp32_rounding_trap"}},
            {{0u, 256, false, "zero_bytes"}},
            {{16u, 0, false, "zero_values"}},
            {{16u, -32, false, "negative_values"}},
            {{0u, 0, false, "zero_zero"}},
        }};
        g_use_synth = true;
        for (const auto& sc : synth) {{
            g_synth_b = sc.b;
            g_synth_v = sc.v;
            const bool got = musa_gguf_type_bpw_le_3p5(0u);
            if (got != sc.exp) {{
                std::fprintf(stderr, "SYNTH_MISMATCH %s b=%zu v=%d got=%d exp=%d\\n",
                             sc.lbl, sc.b, sc.v, int(got), int(sc.exp));
                return 1;
            }}
        }}
        std::printf("BPW_ALL_OK\\n");
        return 0;
    }}
    return 2;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(
            self.tmp_dir, tag, code,
            extra_srcs=[QUANT_TYPES_CPP],
            extra_includes=[QUANT_INCLUDE, QUANT_SRC_DIR],
        )

    def _run_r1_env_and_bpw_checks(self, exe: Path) -> List[str]:
        errs: List[str] = []
        r_bpw = subprocess.run([str(exe), "bpw_table"], capture_output=True, text=True)
        if r_bpw.returncode != 0 or "BPW_ALL_OK" not in r_bpw.stdout:
            errs.append(f"BPW_TABLE_FAIL rc={r_bpw.returncode} out={r_bpw.stdout!r} err={r_bpw.stderr!r}")

        # Algorithm G Env CCT: 8 legal values + 15 adversarial illegal witnesses
        env_table: List[Tuple[Optional[str], Optional[int]]] = [
            (None, 0),
            ("", 0),
            ("0", 0),
            ("1", 0),
            ("main", 0),
            ("MAIN", 0),
            ("auto", 1),
            ("AUTO", 1),
            # Illegal witnesses (must SIGABRT + stderr naming HERD_MUSA_U3_EXPERTS)
            ("2", None),
            ("-1", None),
            ("true", None),
            ("false", None),
            ("Auto", None),
            ("Main", None),
            ("AUTO2", None),
            ("auto ", None),
            (" auto", None),
            ("main1", None),
            ("01", None),
            ("10", None),
            ("a", None),
            ("m", None),
            ("u3", None),
        ]
        for val, exp in env_table:
            env = os.environ.copy()
            if val is None:
                env.pop("HERD_MUSA_U3_EXPERTS", None)
            else:
                env["HERD_MUSA_U3_EXPERTS"] = val
            r = subprocess.run([str(exe), "env"], env=env, capture_output=True, text=True)
            if exp is not None:
                if r.returncode != 0 or r.stdout.strip() != str(exp):
                    errs.append(f"ENV_LEGAL_FAIL val={val!r} exp={exp} rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
            else:
                if r.returncode != -signal.SIGABRT:
                    errs.append(f"ENV_ILLEGAL_NO_ABORT val={val!r} rc={r.returncode} out={r.stdout!r}")
                elif "HERD_MUSA_U3_EXPERTS" not in r.stderr:
                    errs.append(f"ENV_ILLEGAL_STDERR_MISSING_VAR val={val!r} err={r.stderr!r}")
        return errs

    def test_r1_u3_auto_env_and_bpw_cct(self) -> None:
        exe = self._compile_r1_env_and_bpw_harness(self.seams_src, "r1_env_bpw")
        errs = self._run_r1_env_and_bpw_checks(exe)
        self.assertEqual(errs, [], "R1 failures:\n  " + "\n  ".join(errs))

    # -------------------------------------------------------------------------
    # [R1, R2] Live-Extracted 41-Layer Mixed-Quantization Plan & Adaptive Trim
    # -------------------------------------------------------------------------
    def _compile_r2_plan_harness(self, src_override: str, tag: str) -> Path:
        clean = strip_cpp_comments(src_override)
        bpw_fn = extract_function(clean, "musa_gguf_type_bpw_le_3p5")
        auto_fn = extract_function(clean, "musa_u3_experts_auto_enabled")
        sgp_fn = extract_function(clean, "musa_single_gpu_fastpath_enabled") or (
            "static inline bool musa_single_gpu_fastpath_enabled() noexcept { return true; }"
        )
        plan_sec = extract_fill_plan_section(clean)
        self.assertIsNotNone(bpw_fn, "Missing `musa_gguf_type_bpw_le_3p5`")
        self.assertIsNotNone(auto_fn, "Missing `musa_u3_experts_auto_enabled`")
        self.assertIsNotNone(plan_sec, "Missing `musa_fill_expert_cache` plan section")

        code = f"""
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>
#include "strata/quant/types.hpp"

namespace strata::poly {{
inline size_t type_block_bytes(uint32_t tp) {{
    const strata::quant::TypeInfo* t = strata::quant::type_info((int)tp);
    return t ? t->bytes : 0;
}}
inline int type_block_values(uint32_t tp) {{
    const strata::quant::TypeInfo* t = strata::quant::type_info((int)tp);
    return t ? t->blck : 0;
}}
}}  // namespace strata::poly

namespace strata::kernels {{
inline bool native_mmvq_supported(int tp) {{
    return strata::quant::type_info(tp) != nullptr;
}}
}}  // namespace strata::kernels

namespace gm {{
inline bool imma_u3_eligible_shape(int n_in, int n_out) {{
    return (n_in % 256 == 0) && (n_out % 64 == 0);
}}
inline size_t imma_u3_bytes(int n_in, int n_out) {{
    return size_t(n_out) * size_t(n_in / 256) * 100u;
}}
inline size_t imma_u4_align256(size_t b) {{
    return (b + 255u) & ~size_t(255u);
}}
}}  // namespace gm

using strata::poly::type_block_bytes;
using strata::poly::type_block_values;

{bpw_fn}

{auto_fn}

{sgp_fn}

struct Layer {{
    bool moe = true;
    uint32_t gu_type = 0;
    uint32_t u_type = 0;
    uint32_t d_type = 0;
    size_t gu2() const {{ return 600000u; }}
    size_t d_bytes = 300000u;
}};

struct FakeOpt {{
    int vram_reserve_mib = 256;
    int batch = 1;
}};

struct FakeEngine {{
    int device_ = 0;
    int n_layer_ = 40;
    bool split_ = false;
    FakeEngine* next_ = nullptr;
    FakeOpt opt_{{}};
    std::vector<Layer> layers_;
}};

static size_t g_mock_free_b = 0;
static bool g_fallback_called = false;
constexpr int cudaSuccess = 0;

static int cudaMemGetInfo(size_t* free_b, size_t* total_b) {{
    *free_b = g_mock_free_b;
    *total_b = size_t(16384) << 20;
    return cudaSuccess;
}}

static void original_fill_expert_cache(FakeEngine*) {{
    g_fallback_called = true;
}}

struct PlanOut {{
    bool fallback = false;
    int u3_layers = 0;
    int u4_layers = 0;
    int native_layers = 0;
    uint64_t u3_mask = 0;
    uint64_t u4_mask = 0;
    uint64_t layer_mask = 0;
}};

static PlanOut run_plan(FakeEngine* e, int n_embd, int n_ff, int n_exp, size_t free_mib) {{
    g_mock_free_b = free_mib << 20;
    g_fallback_called = false;
    const int moe_layers = int(e->layers_.size());
    const size_t kTail = 256u;
    const size_t u4_slot_bytes = 1597696u;
    const size_t own_scratch_bytes = 16u << 20;
    uint64_t layer_mask = 0;

    PlanOut out{{}};
    auto run_void = [&]() {{
        {plan_sec}
        out.fallback = false;
        out.u3_layers = u3_layers;
        out.u4_layers = u4_layers;
        out.native_layers = native_layers;
        out.u3_mask = u3_mask;
        out.u4_mask = u4_mask;
        out.layer_mask = layer_mask;
    }};
    run_void();
    if (g_fallback_called) out.fallback = true;
    return out;
}}

int main(int argc, char** argv) {{
    if (argc < 5) return 2;
    const char* profile = argv[1];
    const int n_embd = std::atoi(argv[2]);
    const int n_ff = std::atoi(argv[3]);
    const size_t free_mib = size_t(std::atoll(argv[4]));

    using T = strata::quant::Type;
    FakeEngine e;
    e.n_layer_ = 40;
    e.layers_.resize(41);

    if (std::strcmp(profile, "iq2_m") == 0) {{
        for (int i = 0; i < 41; ++i) {{
            e.layers_[i] = Layer{{true, uint32_t(T::IQ2_S), uint32_t(T::IQ2_S), uint32_t(T::IQ3_S)}};
        }}
    }} else if (std::strcmp(profile, "q4_k_xl") == 0) {{
        for (int i = 0; i < 41; ++i) {{
            e.layers_[i] = Layer{{true, uint32_t(T::Q4_K), uint32_t(T::Q4_K), uint32_t(T::Q6_K)}};
        }}
    }} else if (std::strcmp(profile, "mixed_41") == 0) {{
        const uint32_t low_pool[] = {{
            uint32_t(T::IQ3_S), uint32_t(T::Q3_K), uint32_t(T::IQ3_XXS),
            uint32_t(T::IQ2_S), uint32_t(T::IQ2_XS), uint32_t(T::Q2_K),
            uint32_t(T::Q2_0), uint32_t(T::IQ1_M), uint32_t(T::IQ1_S),
        }};
        for (int i = 0; i < 41; ++i) {{
            const uint32_t lt = low_pool[i % (sizeof(low_pool) / sizeof(low_pool[0]))];
            e.layers_[i] = Layer{{true, lt, lt, uint32_t(T::IQ3_S)}};
        }}
        // Sensitive edge layers: blk.0, blk.39 all Q4_K; blk.1 only d_type=Q4_K;
        // blk.2 only u_type=IQ4_XS; blk.3 only gu_type=Q4_0; blk.40 all IQ2_S (draft locked U4 under auto!)
        e.layers_[0]  = Layer{{true, uint32_t(T::Q4_K),  uint32_t(T::Q4_K),   uint32_t(T::Q4_K)}};
        e.layers_[1]  = Layer{{true, uint32_t(T::IQ2_S), uint32_t(T::IQ2_S),  uint32_t(T::Q4_K)}};
        e.layers_[2]  = Layer{{true, uint32_t(T::IQ2_S), uint32_t(T::IQ4_XS), uint32_t(T::IQ3_S)}};
        e.layers_[3]  = Layer{{true, uint32_t(T::Q4_0),  uint32_t(T::IQ2_S),  uint32_t(T::IQ3_S)}};
        e.layers_[39] = Layer{{true, uint32_t(T::Q4_K),  uint32_t(T::Q4_K),   uint32_t(T::Q4_K)}};
        e.layers_[40] = Layer{{true, uint32_t(T::IQ2_S), uint32_t(T::IQ2_S),  uint32_t(T::IQ2_S)}};
    }} else {{
        return 3;
    }}

    PlanOut o = run_plan(&e, n_embd, n_ff, 256, free_mib);
    std::printf("fb=%d u3=%d u4=%d nat=%d u3m=%llx u4m=%llx lm=%llx\\n",
                int(o.fallback), o.u3_layers, o.u4_layers, o.native_layers,
                (unsigned long long)o.u3_mask,
                (unsigned long long)o.u4_mask,
                (unsigned long long)o.layer_mask);
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(
            self.tmp_dir, tag, code,
            extra_srcs=[QUANT_TYPES_CPP],
            extra_includes=[QUANT_INCLUDE, QUANT_SRC_DIR],
        )

    def test_r2_mixed_quant_41_layer_plan_cct(self) -> None:
        exe = self._compile_r2_plan_harness(self.seams_src, "r2_plan")
        # Algorithm G table: (env, profile, n_embd, n_ff, free_mib, exp_u3, exp_u4, exp_nat, blk40_u3)
        cases = [
            (None,   "iq2_m",    2048, 512, 24000, 0,  41, 0, False),
            ("0",    "iq2_m",    2048, 512, 24000, 0,  41, 0, False),
            ("1",    "iq2_m",    2048, 512, 24000, 41, 0,  0, True),
            ("main", "iq2_m",    2048, 512, 24000, 40, 1,  0, False),
            ("auto", "iq2_m",    2048, 512, 24000, 40, 1,  0, False),
            ("AUTO", "iq2_m",    2048, 512, 24000, 40, 1,  0, False),
            ("auto", "q4_k_xl",  2048, 512, 24000, 0,  41, 0, False),
            ("main", "q4_k_xl",  2048, 512, 24000, 40, 1,  0, False),
            # Mixed 41L: blk.0,1,2,3,39,40 -> U4 (6 layers); blk.4..38 -> U3 (35 layers)
            ("auto", "mixed_41", 2048, 512, 24000, 35, 6,  0, False),
            # Non-eligible shape forces all U4 even under auto + iq2_m
            ("auto", "iq2_m",    4096, 512, 24000, 0,  41, 0, False),
            # Tight VRAM adaptive trim on mixed_41:
            # 35 U3 (~10502 MiB) + 6 U4 (~2340 MiB) = 12842 MiB. With reserve=256+16=272 MiB and
            # free=12800 MiB (budget=12528 MiB, short by ~314 MiB), trailing blk.40 (U4->nat saves ~170 MiB)
            # and blk.39 (U4->nat saves ~170 MiB) trim down -> u3=35, u4=4, nat=2!
            ("auto", "mixed_41", 2048, 512, 12800, 35, 4,  2, False),
            # Even tighter: free=12600 MiB (budget=12328 MiB, short by ~514 MiB): trims blk.40(U4), blk.39(U4),
            # blk.38(U3->nat saves ~80 MiB), blk.37(U3), blk.36(U3) -> verify dual-counter decrement!
            ("auto", "mixed_41", 2048, 512, 12600, 32, 4,  5, False),
        ]
        for env_val, prof, ne, nf, fmib, eu3, eu4, enat, blk40_u3 in cases:
            with self.subTest(env=env_val, profile=prof, ne=ne, fmib=fmib):
                env = os.environ.copy()
                env.pop("HERD_MUSA_U4_RESERVE_MIB", None)
                if env_val is None:
                    env.pop("HERD_MUSA_U3_EXPERTS", None)
                else:
                    env["HERD_MUSA_U3_EXPERTS"] = env_val
                r = subprocess.run([str(exe), prof, str(ne), str(nf), str(fmib)], env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"stderr={r.stderr!r}")
                kv = dict(tok.split("=") for tok in r.stdout.strip().split())
                self.assertEqual(int(kv["fb"]), 0)
                self.assertEqual(int(kv["u3"]), eu3, f"stdout={r.stdout!r}")
                self.assertEqual(int(kv["u4"]), eu4, f"stdout={r.stdout!r}")
                self.assertEqual(int(kv["nat"]), enat, f"stdout={r.stdout!r}")
                u3m = int(kv["u3m"], 16)
                u4m = int(kv["u4m"], 16)
                lm = int(kv["lm"], 16)
                self.assertEqual(u3m & u4m, 0, "u3_mask and u4_mask must be strictly disjoint")
                self.assertEqual(u3m | u4m, lm, "layer_mask must equal u3_mask | u4_mask")
                self.assertEqual(bin(u3m).count("1"), eu3)
                self.assertEqual(bin(u4m).count("1"), eu4)
                if enat == 0:
                    self.assertEqual(bool((u3m >> 40) & 1), blk40_u3)
                    self.assertEqual(bool((u4m >> 40) & 1), not blk40_u3)
                if prof == "mixed_41" and env_val == "auto" and enat == 0:
                    for u4_il in (0, 1, 2, 3, 39, 40):
                        self.assertEqual((u4m >> u4_il) & 1, 1, f"blk.{u4_il} must stay U4 under conservative AND")
                        self.assertEqual((u3m >> u4_il) & 1, 0, f"blk.{u4_il} must NOT be U3")
                    for u3_il in range(4, 39):
                        self.assertEqual((u3m >> u3_il) & 1, 1, f"blk.{u3_il} must be U3")

    # -------------------------------------------------------------------------
    # [R3] Live-Compiled `sym_pp_draft_rows2_2step_dev_embed_argmax` (`DRW2_M2`)
    # -------------------------------------------------------------------------
    def _compile_r3_drw2_m2_harness(self, src_override: str, tag: str) -> Path:
        clean = strip_cpp_comments(src_override)
        m2_fn = extract_function(clean, "sym_pp_draft_rows2_2step_dev_embed_argmax")
        self.assertIsNotNone(m2_fn, "Missing `sym_pp_draft_rows2_2step_dev_embed_argmax` in seams.cpp")
        extra_helpers = extract_drw2_m2_helpers(clean, m2_fn)

        code = f"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToDevice = 2;
constexpr int cudaMemcpyDeviceToHost = 3;

struct Likeliest {{
    int32_t token = 0;
    float score = 0.0f;
}};

struct Dev {{
    void* p = reinterpret_cast<void*>(0x1000);
    int n_out = 248320;
    float scale = 1.0f;
}};

struct Layer {{ bool moe = true; }};
struct Block {{ int hc_attn = 11; int hc_ffn = 12; }};

struct Opt {{
    bool graphs = true;
    bool dump = false;
    int window = 3;
    int64_t max_context = 4096;
}};

struct Trace {{
    std::vector<int> wkey;
    int graph_execs = 0;
    std::vector<std::pair<int32_t, int64_t>> inputs;
    size_t cur_h2d_bytes = 0;
    size_t at_h2d_bytes = 0;
    size_t host_at_min_items = 0;
    std::vector<long long> staged_at;
    int eh_concat_rows = -1;
    ptrdiff_t eh_concat_hn_off = -1;
    int d_proj_total_rows = 0;
    int gr_read_attn_rows = -1;
    int64_t block_rows_pos = -1;
    int block_rows_n = -1;
    int64_t block_attend_pos = -1;
    int block_attend_n = -1;
    ptrdiff_t attend_at_off = -1;
    ptrdiff_t attend_r_off = -1;
    ptrdiff_t attend_xn_off = -1;
    ptrdiff_t attend_inj_off = -1;
    ptrdiff_t own_dst_off = -1;
    ptrdiff_t own_src_off = -1;
    size_t own_bytes = 0;
    ptrdiff_t argmax_xn_off = -1;
    int step1_called = 0;
    int64_t step1_pos = -1;
    int step1_src_at_row = -1;
    ptrdiff_t step1_own_off = -1;
    ptrdiff_t step1_at_off = -1;
}};

static Trace g_tr;
static long long g_host_at_buf[32];
static bool g_u3_out = true;
static bool g_force_image_at = false;
static int64_t g_image_pos = -1;
static bool g_force_turns_nonnull = false;
static int64_t g_turn_break_pos = -1;
static int64_t g_room_val = 2048;

struct Qwen4 {{
    int device_ = 1;
    int n_layer_ = 40;
    int n_embd_ = 2048;
    int hc_ = 4;
    int hc_dim_ = 8192;
    int n_vocab_ = 32768;
    int n_used_ = 8;
    int rows_ = 16;
    int buf_rows_ = 8;
    int bound_ = 1;
    int64_t pos_ = 50;
    float rms_eps_ = 1e-6f;
    bool recording_ = false;
    bool whole_rec_ = false;
    bool prompt_scratch_ = false;
    bool block_layer_ = true;
    bool bell_ = false;
    bool card_far_ = false;
    bool prompt_lent_ = false;
    bool work_lent_ = false;
    bool df2_ = false;
    bool moe_left_ = false;
    const float* moe_left_scale_ = nullptr;
    const int32_t* tok_ = nullptr;
    void* st_ = reinterpret_cast<void*>(0x2000);
    void* tok_embd_ = reinterpret_cast<void*>(0x3000);
    uint32_t tok_type_ = 1;
    size_t tok_row_ = 4096;
    Opt opt_{{}};
    Dev d_enorm_{{}}, d_hnorm_{{}}, d_proj_{{}}, output_{{}};
    int d_hc_head_ = 13;
    std::vector<Layer> layers_ = std::vector<Layer>(41);
    std::vector<Block> blocks_ = std::vector<Block>(41);

    std::vector<float> hn_store_ = std::vector<float>(8 * 8192, 0.0f);
    std::vector<float> hr_store_ = std::vector<float>(20 * 2048, 0.0f);
    std::vector<float> cur_store_ = std::vector<float>(8 * 2048, 0.0f);
    std::vector<long long> at_store_ = std::vector<long long>(16, 0);
    std::vector<float> gr_xn_store_ = std::vector<float>(16 * 4096, 0.0f);
    std::vector<float> r_store_ = std::vector<float>(8 * 8192, 0.0f);
    std::vector<float> xn_store_ = std::vector<float>(8 * 2048, 0.0f);
    std::vector<float> xq_store_ = std::vector<float>(8 * 2048, 0.0f);
    std::vector<float> ao_store_ = std::vector<float>(8 * 2048, 0.0f);
    std::vector<float> gr_inj_attn_store_ = std::vector<float>(32, 0.0f);
    std::vector<float> gr_inj_ffn_store_ = std::vector<float>(32, 0.0f);
    std::vector<float> logits_store_ = std::vector<float>(32, 0.0f);

    float* hn_ = hn_store_.data();
    float* h_r_ = hr_store_.data();
    float* cur_ = cur_store_.data();
    long long* at_ = at_store_.data();
    float* gr_xn_ = gr_xn_store_.data();
    float* r_ = r_store_.data();
    float* xn_ = xn_store_.data();
    float* xq_ = xq_store_.data();
    float* ao_ = ao_store_.data();
    float* gr_inj_attn_ = gr_inj_attn_store_.data();
    float* gr_inj_ffn_ = gr_inj_ffn_store_.data();
    float* logits_ = logits_store_.data();

    bool all_cached() const {{ return true; }}
    bool basinkv_on() const {{ return false; }}
    int kv_ring() const {{ return 0; }}
    int card_rows() const {{ return n_used_; }}
    int draft_rows() const {{ return n_vocab_; }}
    bool can_record(int) const {{ return true; }}
    int64_t room(int) const {{ return g_room_val; }}
    void cover(int64_t) {{}}
    int head_key(int il, int k) const {{ return il * 10 + k; }}
    bool image_at(int64_t p) const {{ return g_force_image_at && p == g_image_pos; }}
    const void* turns(int64_t, int n, int64_t*) const {{
        if (g_force_turns_nonnull && n >= 4) return reinterpret_cast<const void*>(1);
        return nullptr;
    }}
    long long turn(int64_t p) const {{
        return (g_turn_break_pos >= 0 && p >= g_turn_break_pos) ? (1000 + p + 5) : (1000 + p);
    }}
    void input(int32_t tok, int64_t pos, float* dst) {{
        g_tr.inputs.push_back({{tok, pos}});
        dst[0] = float(tok);
    }}
    void lin(const Dev&, const float*, float*, int rows, float* = nullptr) {{
        g_tr.d_proj_total_rows += rows;
    }}
    void gr_read(int hc_id, float*, float*, float*, float*, int rows) {{
        if (hc_id == 11) g_tr.gr_read_attn_rows = rows;
    }}
    void block_rows(int64_t pos, int n) {{
        g_tr.block_rows_pos = pos;
        g_tr.block_rows_n = n;
    }}
    void block_attend(int64_t pos, int n) {{
        g_tr.block_attend_pos = pos;
        g_tr.block_attend_n = n;
        g_tr.attend_at_off = at_ - at_store_.data();
        g_tr.attend_r_off = r_ - r_store_.data();
        g_tr.attend_xn_off = xn_ - xn_store_.data();
        g_tr.attend_inj_off = gr_inj_attn_ - gr_inj_attn_store_.data();
    }}
    void gr_read_after_write(int, float*, float*, float*, float*, float*, float*, int) {{}}
    void moe_router(Layer&, int) {{}}
    void moe_shared(Layer&, int, int) {{}}
    bool moe_card(Layer&, int, int, bool, int, int, bool) {{ return true; }}
    bool moe(Layer&, int, int) {{ return false; }}
    void moe_add(int) {{}}
    void layer_tail(Layer&, int, int) {{}}
    void finish_logits(float*, int) {{}}
}};

static Qwen4* g_cur_e = nullptr;

namespace gm {{
struct ImmaU4DenseMeta {{ bool is_u3 = true; }};
static ImmaU4DenseMeta g_u4_meta;
static int g_dummy_exp = 1;
static char g_lds[4096];

inline const void* imma_lookup_u4_experts(const Qwen4*, int) {{ return &g_dummy_exp; }}
inline void* imma_lookup_decode_scratch(const Qwen4*, size_t* b) {{ *b = sizeof(g_lds); return g_lds; }}
inline const ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) {{ g_u4_meta.is_u3 = g_u3_out; return &g_u4_meta; }}
inline bool sym_pp_dev_embed_ensure(int, const void*, uint32_t, size_t, int, int) {{ return true; }}
inline long long* sym_pp_host_at(int, int, size_t min_items) {{
    g_tr.host_at_min_items = min_items;
    return g_host_at_buf;
}}
inline bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta&, const float* xn, int, Likeliest*,
                                  void*, size_t, void*, float, int) {{
    g_tr.argmax_xn_off = xn - g_cur_e->xn_store_.data();
    return true;
}}
inline bool likeliest_rows_musa(const float*, int, int, Likeliest*, void*, size_t, void*) {{ return true; }}
}}  // namespace gm

static bool musa_drft2_dev_embed_enabled() {{ return true; }}
static bool musa_drw2_graph_enabled() {{ return true; }}
static bool musa_draft_graph_enabled() {{ return true; }}
static bool musa_lmhead_fused_argmax_enabled() {{ return true; }}
static bool musa_drw2_fuse_prep_enabled() {{ return false; }}
static const void* musa_layer_slots(const Qwen4*, int) {{ return reinterpret_cast<const void*>(0x4000); }}
static size_t imma_work_scratch_bytes(size_t b) {{ return b; }}

static bool (*herd_q4_drw2_prep_pair)(Qwen4*, int, int64_t) = nullptr;
static void (*herd_q4_drw2_attend_row1)(Qwen4*, int, int64_t) = nullptr;

struct DeferMoeCombineGuard {{}};
struct DummyCache {{}};
static DummyCache g_moe_xn_cache{{}};
static DummyCache g_deferred_shared{{}};
static bool g_allow_defer_moe_combine = false;
static void flush_pending_moe_combine() {{}}
static void invalidate_attn_xn_cache() {{}}
static void likeliest(const float*, int, Likeliest*, void*) {{}}

static int cudaGetDevice(int* d) {{ *d = 1; return cudaSuccess; }}
static int cudaSetDevice(int) {{ return cudaSuccess; }}
static int cudaGetLastError() {{ return cudaSuccess; }}
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t) {{
    if (kind == cudaMemcpyHostToDevice) {{
        if (dst == g_cur_e->cur_) g_tr.cur_h2d_bytes = bytes;
        if (dst == g_cur_e->at_) {{
            g_tr.at_h2d_bytes = bytes;
            const size_t n = bytes / sizeof(long long);
            g_tr.staged_at.assign(static_cast<const long long*>(src),
                                  static_cast<const long long*>(src) + n);
        }}
    }} else if (kind == cudaMemcpyDeviceToDevice) {{
        g_tr.own_dst_off = static_cast<const float*>(dst) - g_cur_e->hn_store_.data();
        g_tr.own_src_off = static_cast<const float*>(src) - g_cur_e->r_store_.data();
        g_tr.own_bytes = bytes;
    }}
    return cudaSuccess;
}}

static void q4_mtp_eh_concat(const float*, const float* hn, const float*, const float*,
                             float*, int, int, int rows, float, void*) {{
    g_tr.eh_concat_rows = rows;
    g_tr.eh_concat_hn_off = hn - g_cur_e->hn_store_.data();
}}

template <typename Fn>
static void sym_pp_exec_graph(Qwen4*, const std::vector<int>& wkey, bool, Fn&& fn) {{
    g_tr.wkey = wkey;
    ++g_tr.graph_execs;
    fn();
}}

static void sym_pp_exec_draft_step1_in_graph(Qwen4* e, int, int64_t pos1, int,
                                             int src_at_row, float* own_src,
                                             const gm::ImmaU4DenseMeta*,
                                             void*, size_t, Likeliest*, Likeliest*) {{
    ++g_tr.step1_called;
    g_tr.step1_pos = pos1;
    g_tr.step1_src_at_row = src_at_row;
    g_tr.step1_own_off = own_src - e->hn_store_.data();
    g_tr.step1_at_off = e->at_ - e->at_store_.data();
}}

{extra_helpers}

{m2_fn}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ std::fprintf(stderr, "FAIL: %s\\n", (msg)); return 1; }} }} while (0)

int main() {{
    Likeliest d_dst[4]{{}}, h_dst[4]{{}};

    // 1. Happy path exact contract verification
    {{
        Qwen4 e;
        g_cur_e = &e;
        g_tr = Trace{{}};
        g_u3_out = true;
        g_force_image_at = false;
        g_force_turns_nonnull = false;
        g_turn_break_pos = -1;
        g_room_val = 2048;

        const bool ok = sym_pp_draft_rows2_2step_dev_embed_argmax(&e, 101, 202, 303, d_dst, h_dst, 3, 1);
        CHECK(ok, "happy path must return true");
        CHECK(g_tr.graph_execs == 1, "must execute exactly 1 graph");
        CHECK(!g_tr.wkey.empty(), "wkey must be non-empty");
        CHECK(g_tr.wkey[0] != 0x44525733 && g_tr.wkey[0] != 0x44524632 && g_tr.wkey[0] != 0x44525732,
              "wkey[0] must be distinct from DRW3/DRF2/DRW2");
        CHECK(g_tr.inputs.size() == 3, "must stage 3 token embeddings");
        CHECK(g_tr.inputs[0].first == 101 && g_tr.inputs[0].second == 51, "input[0] must be (tok_keep1, pos+1)");
        CHECK(g_tr.inputs[1].first == 202 && g_tr.inputs[1].second == 52, "input[1] must be (tok_keep2, pos+2)");
        CHECK(g_tr.inputs[2].first == 303 && g_tr.inputs[2].second == 53, "input[2] must be (tok_next, pos+3)");
        CHECK(g_tr.cur_h2d_bytes == 3u * size_t(e.n_embd_) * sizeof(float), "cur_ H2D must copy 3 rows");
        CHECK(g_tr.host_at_min_items >= 6u, "sym_pp_host_at must request >= 6 items");
        CHECK(g_tr.at_h2d_bytes == 6u * sizeof(long long), "at_ H2D must copy 6 long longs");
        CHECK(g_tr.staged_at.size() == 6 &&
              g_tr.staged_at[0] == 51 && g_tr.staged_at[1] == 1051 &&
              g_tr.staged_at[2] == 52 && g_tr.staged_at[3] == 1052 &&
              g_tr.staged_at[4] == 53 && g_tr.staged_at[5] == 1053,
              "staged at_ positions/turns mismatch");
        CHECK(g_tr.eh_concat_rows == 3, "q4_mtp_eh_concat must process 3 rows");
        CHECK(g_tr.eh_concat_hn_off == e.hc_dim_, "q4_mtp_eh_concat must read hn_ + 1*dh");
        CHECK(g_tr.d_proj_total_rows == 3 * e.hc_, "d_proj must run 3 * hc_ rows");
        CHECK(g_tr.gr_read_attn_rows == 3, "gr_read(hc_attn) must run 3 rows");
        CHECK(g_tr.block_rows_pos == 51 && g_tr.block_rows_n == 2, "must commit 2 rows via block_rows(pos+1, 2)");
        CHECK(g_tr.block_attend_pos == 53 && g_tr.block_attend_n == 1, "must attend row2 at pos+3");
        CHECK(g_tr.attend_at_off == 4, "PhaseB pointer shift: at_ must advance by +4");
        CHECK(g_tr.attend_r_off == 2 * e.hc_dim_, "PhaseB pointer shift: r_ must advance by +2*dh");
        CHECK(g_tr.attend_xn_off == 2 * e.n_embd_, "PhaseB pointer shift: xn_ must advance by +2*e_row");
        CHECK(g_tr.attend_inj_off == 2 * e.hc_, "PhaseB pointer shift: gr_inj_attn_ must advance by +2*hc_");
        CHECK(g_tr.own_dst_off == 5 * e.hc_dim_ && g_tr.own_src_off == 2 * e.hc_dim_ &&
              g_tr.own_bytes == size_t(e.hc_dim_) * sizeof(float),
              "own copy must move r_+2*dh -> hn_+5*dh");
        CHECK(g_tr.argmax_xn_off == 2 * e.n_embd_, "step0 argmax must read xn_+2*e_row");
        CHECK(g_tr.step1_called == 1 && g_tr.step1_pos == 54 && g_tr.step1_src_at_row == 2 &&
              g_tr.step1_own_off == 5 * e.hc_dim_ && g_tr.step1_at_off == 0,
              "step1 must run with pos=54, src_at_row=2, own=hn_+5*dh, and restored base e->at_");
        // Post-return pointer restoration check
        CHECK(e.at_ == e.at_store_.data() && e.r_ == e.r_store_.data() &&
              e.xn_ == e.xn_store_.data() && e.gr_inj_attn_ == e.gr_inj_attn_store_.data(),
              "PhaseBShiftGuard must restore all base pointers on return");
    }}

    // 2. Fail-closed boundary rejection table (14 adversarial edge cases, all must return false + 0 graph execs)
    auto expect_reject = [&](const char* lbl, std::function<void(Qwen4&, int32_t&, int32_t&, int32_t&)> mut) -> int {{
        Qwen4 e;
        g_cur_e = &e;
        g_tr = Trace{{}};
        g_u3_out = true;
        g_force_image_at = false;
        g_image_pos = -1;
        g_force_turns_nonnull = false;
        g_turn_break_pos = -1;
        g_room_val = 2048;
        int32_t tk1 = 10, tk2 = 20, tkn = 30;
        mut(e, tk1, tk2, tkn);
        const bool ok = sym_pp_draft_rows2_2step_dev_embed_argmax(&e, tk1, tk2, tkn, d_dst, h_dst, 3, 0);
        if (ok || g_tr.graph_execs != 0) {{
            std::fprintf(stderr, "REJECT_FAIL %s ok=%d execs=%d\\n", lbl, int(ok), g_tr.graph_execs);
            return 1;
        }}
        return 0;
    }};

    CHECK(expect_reject("step_cap_2_insufficient", [](Qwen4& e, int32_t&, int32_t&, int32_t&) {{
        e.buf_rows_ = 4; // step_cap = 2 < 3!
    }}) == 0, "step_cap_2");
    CHECK(expect_reject("rows_lt_step_cap_3", [](Qwen4& e, int32_t&, int32_t&, int32_t&) {{
        e.rows_ = 11; // 11/4 = 2 < 3
    }}) == 0, "rows_11");
    CHECK(expect_reject("max_context_off_by_1", [](Qwen4& e, int32_t&, int32_t&, int32_t&) {{
        e.opt_.max_context = 54; // pos_step1 = 54 -> pos_step1 + 1 = 55 > 54
    }}) == 0, "max_context");
    CHECK(expect_reject("tok_keep1_neg", [](Qwen4&, int32_t& a, int32_t&, int32_t&) {{ a = -1; }}) == 0, "tk1");
    CHECK(expect_reject("tok_keep2_oob", [](Qwen4& e, int32_t&, int32_t& b, int32_t&) {{ b = e.n_vocab_; }}) == 0, "tk2");
    CHECK(expect_reject("tok_next_oob",  [](Qwen4& e, int32_t&, int32_t&, int32_t& c) {{ c = e.n_vocab_; }}) == 0, "tkn");
    CHECK(expect_reject("image_at_keep1", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_force_image_at = true; g_image_pos = 51; }}) == 0, "img1");
    CHECK(expect_reject("image_at_keep2", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_force_image_at = true; g_image_pos = 52; }}) == 0, "img2");
    CHECK(expect_reject("image_at_next",  [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_force_image_at = true; g_image_pos = 53; }}) == 0, "img3");
    CHECK(expect_reject("image_at_step1", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_force_image_at = true; g_image_pos = 54; }}) == 0, "img4");
    CHECK(expect_reject("turns_4_nonnull", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_force_turns_nonnull = true; }}) == 0, "turns4");
    CHECK(expect_reject("turn_discontinuity_step1", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_turn_break_pos = 54; }}) == 0, "turn_step1");
    CHECK(expect_reject("room_too_small_for_step1", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_room_val = 54; }}) == 0, "room");
    CHECK(expect_reject("window_lt_3", [](Qwen4& e, int32_t&, int32_t&, int32_t&) {{ e.opt_.window = 2; }}) == 0, "win2");
    CHECK(expect_reject("out_not_u3", [](Qwen4&, int32_t&, int32_t&, int32_t&) {{ g_u3_out = false; }}) == 0, "not_u3");

    std::printf("DRW2_M2_ALL_OK\\n");
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def test_r3_drw2_m2_single_graph_contract(self) -> None:
        exe = self._compile_r3_drw2_m2_harness(self.seams_src, "r3_drw2_m2")
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"out={r.stdout!r}\nerr={r.stderr!r}")
        self.assertIn("DRW2_M2_ALL_OK", r.stdout)

    # -------------------------------------------------------------------------
    # [R4] Live-Compiled B=2 `wlen=3` State Machine & Hidden Pitfalls Simulator
    # -------------------------------------------------------------------------
    def _compile_r4_tiktok_state_machine(self, src_override: str, tag: str) -> Path:
        clean = strip_cpp_comments(src_override)
        ext = extract_tiktok_n2_body(clean)
        self.assertIsNotNone(ext, "Could not extract `else if (N == 2)` body from `musa_sym_pp_bgen_mtp_tiktok`")
        assert ext is not None
        n2_helpers, n2_body = ext

        code = f"""
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToDevice = 2;

struct Likeliest {{
    int32_t token = 0;
    float score = 0.0f;
}};

struct Stats {{ int64_t tokens = 0; }};
struct Opt {{ int64_t max_context = 4096; }};

struct SimEngine {{
    int hc_dim_ = 8192;
    size_t rec_n_ = 16;
    int64_t pos_ = 100;
    int64_t ahead_pos_ = 100;
    int32_t ahead_tok_ = 10;
    int win_ = 3;
    bool draft_ = true;
    Opt opt_{{}};
    Stats stats_{{}};
    std::vector<float> state_buf_ = std::vector<float>(16, -1.0f);
    std::vector<float> hn_buf_ = std::vector<float>(8 * 8192, 0.0f);
    std::vector<Likeliest> d_picks_buf_ = std::vector<Likeliest>(8);
    std::vector<Likeliest> h_picks_buf_ = std::vector<Likeliest>(8);
    float* state_ = state_buf_.data();
    float* hn_ = hn_buf_.data();
    Likeliest* d_picks_ = d_picks_buf_.data();
    Likeliest* h_picks_ = h_picks_buf_.data();

    int hold_seq = -1;
    int keep_calls = 0;
    int64_t last_keep_pos = -1;
    int last_keep_n = -1;
    int after_keep_calls = 0;
    int64_t last_after_keep_pos = -1;
    int truncate_calls = 0;
    int64_t last_trunc_pos = -1;
    int last_trunc_kept = -1;
    int last_trunc_wlen = -1;
    int draft_rows_calls = 0;

    void hold(int seq) {{ hold_seq = seq; }}
    void on_keep(int64_t p, int k) {{ ++keep_calls; last_keep_pos = p; last_keep_n = k; }}
    void on_after_keep(int64_t p) {{ ++after_keep_calls; last_after_keep_pos = p; }}
    void on_keep_truncate(int64_t p, int k, int w) {{
        ++truncate_calls;
        last_trunc_pos = p;
        last_trunc_kept = k;
        last_trunc_wlen = w;
    }}
    void draft_rows(const int32_t*, int, int) {{ ++draft_rows_calls; }}
}};

struct SlotState {{
    int seq = 0;
    int b = 0;
    int wlen = 2;
    int mtp_wlen = 2;
    bool use_wlen3 = false;
    uint32_t parity0 = 0;
    uint32_t parity1 = 0;
    int32_t toks[8] = {{10, 20, 30, 40, 0, 0, 0, 0}};
    float* snap1 = nullptr;
}};

struct SymSlotLayout {{
    int32_t next = 99;
    bool active = true;
    bool stop = false;
}};

namespace bp {{
enum class Gpu {{ dr }};
enum class Draft {{ drw2, fallback }};
enum class Host {{ emit_keep }};
}}

struct FakeProf {{
    int drw2_records = 0;
    int fallback_records = 0;
    template <typename Fn>
    auto gpu(bp::Gpu, Fn&& fn) {{ return fn(); }}
    void record_draft(bp::Draft d) {{
        if (d == bp::Draft::drw2) ++drw2_records;
        else ++fallback_records;
    }}
    int time(bp::Host) {{ return 0; }}
}};

namespace gm {{
inline void sym_lmhead_abort_gpu0_wait(void*) {{}}
}}

struct PendingCopy {{
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    bool tagged = false;
    bool committed_to_st1 = false;
}};

struct CausalRuntime {{
    cudaStream_t st1 = reinterpret_cast<void*>(0x101);
    cudaStream_t st0 = reinterpret_cast<void*>(0x100);
    cudaStream_t st1_copy = reinterpret_cast<void*>(0x102);
    cudaEvent_t ev_dr = reinterpret_cast<void*>(0x201);
    cudaEvent_t ev_pre_copy1 = reinterpret_cast<void*>(0x202);
    cudaEvent_t ev_post_copy1 = reinterpret_cast<void*>(0x203);

    int st1_d2d_count = 0;
    int copy_stream_d2d_count = 0;
    bool ev_pre_recorded = false;
    bool copy_waited_pre = false;
    bool ev_post_recorded = false;
    bool st1_waited_post = false;
    std::vector<PendingCopy> pending_copy_stream;

    // Observed state_ at the exact moment stage1(nxt) launches on st1!
    bool stage1_saw_state = false;
    float state_at_stage1 = -999.0f;

    // Calls recorded
    int drw2_r1_step0 = 0;
    int drw2_r1_2step = 0;
    int drw2_r1_3step = 0;
    int drw2_r2_step0 = 0;
    int drw2_r2_2step = 0;
    int drw2_r2_3step = 0;
    int drft_calls = 0;
    int copy2_calls = 0;
    ptrdiff_t copy2_src_hn_off = -1;
    ptrdiff_t copy2_dst_hn_off = -1;
    int copy2_n = -1;

    bool allow_drw2 = true;
    bool fail_stage1 = false;
    bool fail_stage0 = false;
    SimEngine* e1_ptr = nullptr;
}};

static CausalRuntime g_rt;

static int cudaSetDevice(int) {{ return cudaSuccess; }}
static int cudaStreamSynchronize(cudaStream_t) {{ return cudaSuccess; }}
static void bgen_check_cuda(int rc, const char* msg) {{
    if (rc != cudaSuccess) throw std::runtime_error(msg);
}}
static int cudaEventRecord(cudaEvent_t ev, cudaStream_t st) {{
    if (ev == g_rt.ev_pre_copy1 && st == g_rt.st1) g_rt.ev_pre_recorded = true;
    if (ev == g_rt.ev_post_copy1 && st == g_rt.st1_copy) {{
        g_rt.ev_post_recorded = true;
        for (auto& pc : g_rt.pending_copy_stream) pc.tagged = true;
    }}
    return cudaSuccess;
}}
static int cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned) {{
    if (st == g_rt.st1_copy && ev == g_rt.ev_pre_copy1) g_rt.copy_waited_pre = true;
    if (st == g_rt.st1 && ev == g_rt.ev_post_copy1) {{
        g_rt.st1_waited_post = true;
        for (auto& pc : g_rt.pending_copy_stream) {{
            if (pc.tagged && !pc.committed_to_st1) {{
                std::memcpy(pc.dst, pc.src, pc.bytes);
                pc.committed_to_st1 = true;
            }}
        }}
    }}
    return cudaSuccess;
}}
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t st) {{
    if (kind == cudaMemcpyDeviceToDevice) {{
        if (st == g_rt.st1) {{
            ++g_rt.st1_d2d_count;
            std::memcpy(dst, src, bytes);
        }} else if (st == g_rt.st1_copy) {{
            ++g_rt.copy_stream_d2d_count;
            // Defer visibility on st1 until st1 waits on ev_post_copy1!
            g_rt.pending_copy_stream.push_back(PendingCopy{{dst, src, bytes, false, false}});
        }}
    }}
    return cudaSuccess;
}}

static void copy2(const float* src, float* dst, int n, const void*, void*, int, cudaStream_t) {{
    ++g_rt.copy2_calls;
    g_rt.copy2_src_hn_off = src - g_rt.e1_ptr->hn_;
    g_rt.copy2_dst_hn_off = dst - g_rt.e1_ptr->hn_;
    g_rt.copy2_n = n;
}}

static bool sym_pp_draft_rows1_step0_fused_argmax(SimEngine*, int32_t, int32_t, Likeliest*, Likeliest* h, int, int, int = 0, bool = false) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r1_step0;
    h[0].token = 501;
    return true;
}}
static bool sym_pp_draft_rows1_2step_dev_embed_argmax(SimEngine*, int32_t, int32_t, Likeliest*, Likeliest* h, int, int) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r1_2step;
    h[0].token = 501; h[1].token = 502;
    return true;
}}
static bool sym_pp_draft_rows1_3step_dev_embed_argmax(SimEngine*, int32_t, int32_t, Likeliest*, Likeliest* h, int, int) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r1_3step;
    h[0].token = 501; h[1].token = 502; h[2].token = 503;
    return true;
}}
static bool sym_pp_draft_rows2_step0_fused_argmax(SimEngine*, int32_t, int32_t, int32_t, Likeliest*, Likeliest* h, int, int, int = 0, bool = false) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r2_step0;
    h[0].token = 601;
    return true;
}}
static bool sym_pp_draft_rows2_2step_dev_embed_argmax(SimEngine*, int32_t, int32_t, int32_t, Likeliest*, Likeliest* h, int, int) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r2_2step;
    h[0].token = 601; h[1].token = 602;
    return true;
}}
static bool sym_pp_draft_rows2_3step_dev_embed_argmax(SimEngine*, int32_t, int32_t, int32_t, Likeliest*, Likeliest* h, int, int) {{
    if (!g_rt.allow_drw2) return false;
    ++g_rt.drw2_r2_3step;
    h[0].token = 601; h[1].token = 602; h[2].token = 603;
    return true;
}}
static bool sym_pp_draft_2step_dev_embed_argmax(SimEngine*, int32_t, Likeliest*, Likeliest* h, int, int) {{
    ++g_rt.drft_calls;
    h[0].token = 701; h[1].token = 702;
    return true;
}}
static bool sym_pp_draft_3step_dev_embed_argmax(SimEngine*, int32_t, Likeliest*, Likeliest* h, int, int) {{
    ++g_rt.drft_calls;
    h[0].token = 701; h[1].token = 702; h[2].token = 703;
    return true;
}}
static bool sym_pp_draft_step_fused_argmax(SimEngine*, int32_t, int, Likeliest*, Likeliest* h, int, int, int = 0, bool = false) {{
    ++g_rt.drft_calls;
    h[0].token = 701;
    return true;
}}
static bool sym_pp_window_stage1(SimEngine* e1, const int32_t*, int, bool, int, int, float*, int) {{
    g_rt.stage1_saw_state = true;
    g_rt.state_at_stage1 = e1->state_[0];
    return !g_rt.fail_stage1;
}}
static bool sym_pp_window_stage0(SimEngine*, const int32_t*, int, void*, int, int, float*, int, bool) {{
    return !g_rt.fail_stage0;
}}
static bool sym_pp_preload_stage0_row0(SimEngine*, int32_t, int) {{ return true; }}

struct SimCase {{
    int branch;       // 0=normal(!wlen3 && !hyb), 1=wlen3, 2=hybrid(want_k=2), 3=hybrid(want_k=1)
    int wlen;         // 2, 3, 4
    int kept_cur;     // 1, 2, 3 (<= wlen)
    bool use_pingpong;
    bool has_copy_st;
    bool allow_drw2;
    int early_exit;   // 0=none, 1=st1_fail, 2=st0_fail
}};

static int run_sim_case(const SimCase& c) {{
    g_rt = CausalRuntime{{}};
    g_rt.allow_drw2 = c.allow_drw2;
    g_rt.fail_stage1 = (c.early_exit == 1);
    g_rt.fail_stage0 = (c.early_exit == 2);

    SimEngine e0, e1_obj;
    SimEngine* e1 = &e1_obj;
    SimEngine* q4_1 = e1;
    g_rt.e1_ptr = e1;

    // Distinct snapshot fingerprints per kept index: snap[k-1] has value 100.0f * k
    std::vector<float> snap1_buf(4 * e1->rec_n_, 0.0f);
    for (int k = 1; k <= 4; ++k) {{
        for (size_t j = 0; j < e1->rec_n_; ++j) {{
            snap1_buf[size_t(k - 1) * e1->rec_n_ + j] = float(100 * k);
        }}
    }}
    std::fill(e1->state_buf_.begin(), e1->state_buf_.end(), 999.0f); // sentinel = unrolled state

    std::array<SlotState, 2> S{{}};
    S[0].seq = 0; S[0].b = 0; S[0].wlen = c.wlen; S[0].use_wlen3 = (c.branch == 1); S[0].snap1 = snap1_buf.data();
    S[1].seq = 1; S[1].b = 1; S[1].wlen = 2; S[1].snap1 = snap1_buf.data();
    std::array<SymSlotLayout, 2> slots{{}};
    const SymSlotLayout& sl_cur = slots[0];

    int cur = 0, nxt = 1, nxt2 = 0, mb_cur = 0, mb_nxt = 1;
    int rounds_done = 0;
    const int64_t pos_old = e1->pos_;
    const int kept_cur = c.kept_cur;
    const int64_t pos_after = pos_old + kept_cur;
    const bool want_next_cur = true;
    const bool use_pingpong = c.use_pingpong;
    const bool b2_hybrid_ready = (c.branch == 2 || c.branch == 3);
    const int b2_hybrid_mtp_steps = (c.branch == 2) ? 2 : 1;
    const int b2_hybrid_max_wlen = 4;
    const bool b2_hybrid_suffix_on = false;
    const bool b2_suffix_mtp_ready = false;
    const bool b2_wlen3_ready = (c.branch == 1);
    const int dr0_dst = 3;
    constexpr int kDr1Dst = 4;
    const int b2_split_b = 0;
    bool keep0_done = false;
    struct WaitGuard {{ bool armed = false; }} wait_guard{{}};

    cudaStream_t st1 = g_rt.st1;
    cudaStream_t st0 = g_rt.st0;
    cudaStream_t st1_copy = c.has_copy_st ? g_rt.st1_copy : nullptr;
    cudaEvent_t ev_dr = g_rt.ev_dr;
    cudaEvent_t ev_pre_copy1 = c.has_copy_st ? g_rt.ev_pre_copy1 : nullptr;
    cudaEvent_t ev_post_copy1 = c.has_copy_st ? g_rt.ev_post_copy1 : nullptr;

    FakeProf prof;
    int pending_emit = 0;
    auto flush_emitted_tokens = [](int&) {{}};
    auto wait_native_draft = []() {{}};
    auto can_guess_next = [](const SymSlotLayout&, int64_t) {{ return true; }};
    auto can_guess_step2 = [](const SymSlotLayout&, int64_t) {{ return true; }};
    auto can_guess_k = [](const SymSlotLayout&, int, int64_t, int) {{ return true; }};
    auto keep_gpu0 = [](int, int) {{}};
    auto pp1_snap = [](int) -> float* {{ return nullptr; }};
    auto pp1_key = [](int) -> int {{ return 0; }};
    auto pp0_snap = [](int) -> float* {{ return nullptr; }};
    auto pp0_key = [](int) -> int {{ return 0; }};
    auto extend_with_suffix_hybrid = [](int, int64_t, int, int) {{ return 0; }};
    auto extend_with_suffix = [](int, int64_t, int32_t) {{ return 0; }};
    struct Pp0Guard {{ void disarm() {{}} }};
    auto arm_pp0 = [](int) {{ return Pp0Guard{{}}; }};
    auto stage1_with_profile = [&](int, int, auto&& fn) {{ return fn(); }};
    auto stage0_with_profile = [&](auto&& fn) {{ return fn(); }};
    auto launch_draft_slot = [&](int, int dst, int, cudaEvent_t, int = 0, bool* = nullptr) {{
        ++g_rt.drft_calls;
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = sl_cur.next;
        e1->h_picks_[dst].token = 701;
        return true;
    }};
    auto launch_draft_slot_step = [&](int, int32_t, int step_i, int dst, int, cudaEvent_t, int, bool*, bool) {{
        ++g_rt.drft_calls;
        if (step_i == 0) {{
            e1->ahead_pos_ = e1->pos_;
            e1->ahead_tok_ = sl_cur.next;
        }}
        e1->h_picks_[dst].token = 702;
        return true;
    }};

    struct DeferredStateRestore {{
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    }};

    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* defer_state = nullptr) {{
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {{
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {{
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (use_pingpong) {{
                    S[size_t(idx)].parity1 ^= 1u;
                }} else if (defer_state) {{
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                }} else {{
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 snapshot");
                }}
            }}
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }}
        if (e1->draft_) {{
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }}
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    }};

    {n2_helpers}

    bool caught_st1_throw = false;
    try {{
        for (int _once = 0; _once < 1; ++_once) {{
            {n2_body}
        }}
    }} catch (const std::runtime_error&) {{
        caught_st1_throw = true;
    }}

    auto fail = [&](const char* reason) -> int {{
        std::fprintf(stderr,
                     "SIM_FAIL [br=%d wlen=%d kept=%d pp=%d cp=%d allow=%d exit=%d]: %s "
                     "(drw2_rec=%d fb_rec=%d r1_s0=%d r1_2s=%d r2_2s=%d trunc=%d state=%.1f par=%u copy2=%d off=%td)\\n",
                     c.branch, c.wlen, c.kept_cur, int(c.use_pingpong), int(c.has_copy_st),
                     int(c.allow_drw2), c.early_exit, reason,
                     prof.drw2_records, prof.fallback_records,
                     g_rt.drw2_r1_step0, g_rt.drw2_r1_2step, g_rt.drw2_r2_2step,
                     e1->truncate_calls, g_rt.state_at_stage1, S[0].parity1,
                     g_rt.copy2_calls, g_rt.copy2_src_hn_off);
        return 1;
    }};

    // 1. Universal Engine accounting invariants
    if (e1->keep_calls != 1 || e1->last_keep_pos != pos_old || e1->last_keep_n != c.kept_cur)
        return fail("on_keep count/args mismatch");
    if (e1->after_keep_calls != 1 || e1->last_after_keep_pos != pos_old + c.kept_cur)
        return fail("on_after_keep count/args mismatch");
    if (e1->pos_ != pos_old + c.kept_cur)
        return fail("e1->pos_ mismatch");
    if (e1->stats_.tokens != c.kept_cur)
        return fail("e1->stats_.tokens mismatch");
    if (e1->ahead_pos_ != pos_old + c.kept_cur || e1->ahead_tok_ != sl_cur.next)
        return fail("ahead_pos_/ahead_tok_ invariant broken (must stay at pos_old + kept_cur, NEVER +1)");

    // 2. DRW2 routing expectations (killing wlen==2 hard-lock bug!)
    const bool expect_drw2_k2 = c.allow_drw2 && c.kept_cur == 2 && c.wlen >= 2 && (!c.use_pingpong || c.wlen == 2);
    const bool expect_drw2_k3 = c.allow_drw2 && c.kept_cur == 3 && c.wlen >= 3 && (!c.use_pingpong || c.wlen == 3) &&
                                (c.branch == 1 || c.branch == 2);
    if (expect_drw2_k2 && prof.drw2_records != 1)
        return fail("expected DRW2 hit for kept_cur==2 && wlen>=2");
    if (expect_drw2_k3 && (prof.drw2_records != 1 || g_rt.drw2_r2_2step != 1))
        return fail("expected DRW2_M2 hit for kept_cur==3 && wlen>=3");
    if (c.kept_cur == 1 && prof.drw2_records != 0)
        return fail("kept_cur==1 must NEVER hit DRW2");

    // 3. Hidden Pitfall #1: partial truncation state_ rollback + on_keep_truncate + pingpong parity
    if (c.kept_cur < c.wlen) {{
        if (e1->truncate_calls != 1 || e1->last_trunc_pos != pos_old + c.kept_cur ||
            e1->last_trunc_kept != c.kept_cur || e1->last_trunc_wlen != c.wlen)
            return fail("Pitfall #1: on_keep_truncate must be called EXACTLY ONCE with (pos_old+kept, kept, wlen)");
        if (c.use_pingpong) {{
            if (S[0].parity1 != 1u)
                return fail("Pitfall #1b: use_pingpong partial truncation MUST flip S[cur].parity1");
        }} else {{
            const float exp_val = float(100 * c.kept_cur);
            if (!g_rt.stage1_saw_state || g_rt.state_at_stage1 != exp_val)
                return fail("Pitfall #1: e1->state_ NOT restored (or st1_copy NOT joined) before stage1(nxt)");
        }}
    }} else {{
        if (e1->truncate_calls != 0)
            return fail("full acceptance (kept == wlen) must NOT call on_keep_truncate");
        if (g_rt.stage1_saw_state && g_rt.state_at_stage1 != 999.0f)
            return fail("full acceptance must NOT overwrite e1->state_");
        if (S[0].parity1 != 0u)
            return fail("full acceptance must NOT flip parity1");
    }}

    // 4. Hidden Pitfall #2: early-exit hn_[0] restoration must use `drw2_kept * hc_dim_`, NOT hardcoded `2u`!
    if (c.early_exit == 1 && !caught_st1_throw)
        return fail("st1 failure must throw");
    if (c.early_exit != 0) {{
        if (prof.drw2_records == 1) {{
            const ptrdiff_t exp_off = ptrdiff_t(c.kept_cur) * ptrdiff_t(e1->hc_dim_);
            if (g_rt.copy2_calls != 1 || g_rt.copy2_src_hn_off != exp_off ||
                g_rt.copy2_dst_hn_off != 0 || g_rt.copy2_n != e1->hc_dim_)
                return fail("Pitfall #2: early-exit copy2 must restore hn_[0] from hn_ + drw2_kept * hc_dim_");
        }} else {{
            if (g_rt.copy2_calls != 0)
                return fail("non-DRW2 early exit must not invoke DRW2 hn_ copy2");
        }}
    }} else {{
        if (g_rt.copy2_calls != 0)
            return fail("steady-state beat must not invoke early-exit copy2");
    }}
    return 0;
}}

int main() {{
    int n_run = 0;
    for (int br : {{0, 1, 2, 3}}) {{
        for (int wlen : {{2, 3, 4}}) {{
            for (int kept = 1; kept <= std::min(3, wlen); ++kept) {{
                for (bool pp : {{false, true}}) {{
                    for (bool cp : {{false, true}}) {{
                        for (bool allow : {{true, false}}) {{
                            for (int ex : {{0, 1, 2}}) {{
                                // Prune uninteresting redundant combinations while keeping 100% of error-prone interactions
                                if (!allow && (ex != 0 || cp)) continue;
                                if (ex != 0 && cp) continue;
                                if (run_sim_case(SimCase{{br, wlen, kept, pp, cp, allow, ex}}) != 0) return 1;
                                ++n_run;
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}
    std::printf("TIKTOK_SIM_OK cases=%d\\n", n_run);
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def test_r4_b2_wlen3_state_machine_and_pitfalls(self) -> None:
        exe = self._compile_r4_tiktok_state_machine(self.seams_src, "r4_tiktok_sim")
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"out={r.stdout!r}\nerr={r.stderr!r}")
        self.assertIn("TIKTOK_SIM_OK", r.stdout)

    # -------------------------------------------------------------------------
    # [R5] Live-Compiled `lin_raw` `g_pending_ph128` Poka-Yoke Fail-Closed CCT
    # -------------------------------------------------------------------------
    def _compile_r5_ph128_harness(self, src_override: str, tag: str) -> Path:
        clean = strip_cpp_comments(src_override)
        ph_blk = extract_lin_raw_ph128_block(clean)
        self.assertIsNotNone(ph_blk, "Missing `if (g_pending_ph128.valid)` block in `lin_raw`")

        code = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct PendingPerHead128 {{
    const void* expected_x = nullptr;
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
}};

thread_local PendingPerHead128 g_pending_ph128{{}};
inline void clear_pending_ph128() noexcept {{ g_pending_ph128 = {{}}; }}

static int g_inv_xn_calls = 0;
static void invalidate_attn_xn_cache() noexcept {{ ++g_inv_xn_calls; }}

namespace gm {{
struct ImmaU4DenseMeta {{
    int n_in = 2048;
    size_t smooth_off = 0;
    int asym_group = 0;
    bool is_u3 = false;
}};
struct ImmaPerHead128X {{ void* q8; int n_in; int rows; }};

static bool g_has_u4 = true;
static ImmaU4DenseMeta g_u4{{}};
static bool g_backend_ret = true;
static int g_backend_calls = 0;

inline const ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) {{
    return g_has_u4 ? &g_u4 : nullptr;
}}
inline ImmaPerHead128X imma_ph128_view_from_q8(void* q8, int n_in, int rows) {{
    return ImmaPerHead128X{{q8, n_in, rows}};
}}
inline bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta&, const ImmaPerHead128X&,
                                            float*, void*, float) {{
    ++g_backend_calls;
    return g_backend_ret;
}}
}}  // namespace gm

struct FakeOpt {{ bool dump = false; }};
struct FakeEngine {{
    FakeOpt opt_{{}};
    void* st_ = reinterpret_cast<void*>(0xAA00);
    float* xn_ = reinterpret_cast<float*>(0xBB00);
}};
struct FakeW {{
    void* p = reinterpret_cast<void*>(0xCC00);
    int n_in = 2048;
    int n_out = 2048;
    float scale = 1.0f;
}};

static const char* run_lin_raw_ph128(FakeEngine* e, const FakeW& w, const float* x, float* y,
                                     int rows, bool xq_is_half, int rows_per_x) {{
    bool handled = true;
    auto run_void = [&]() {{
        {ph_blk}
        handled = false;
    }};
    run_void();
    return handled ? "HANDLED" : "FALLTHROUGH";
}}

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    const char* mode = argv[1];

    FakeEngine e;
    FakeW w;
    float dummy_x = 0.0f, dummy_x2 = 0.0f, dummy_y = 0.0f;
    char dummy_q8[64]{{}};
    const float* x = &dummy_x;
    float* y = &dummy_y;
    int rows = 4;
    bool xq_is_half = false;
    int rows_per_x = 0;

    g_pending_ph128 = PendingPerHead128{{x, dummy_q8, 2048, 4, e.st_, true}};
    gm::g_has_u4 = true;
    gm::g_u4 = gm::ImmaU4DenseMeta{{2048, 0, 0, false}};
    gm::g_backend_ret = true;
    gm::g_backend_calls = 0;
    g_inv_xn_calls = 0;

    if (std::strcmp(mode, "ok_non_xn") == 0) {{
        // default
    }} else if (std::strcmp(mode, "ok_xn") == 0) {{
        y = e.xn_;
    }} else if (std::strcmp(mode, "ok_n4096_r16") == 0) {{
        w.n_in = 4096; rows = 16;
        g_pending_ph128.n_in = 4096; g_pending_ph128.rows = 16;
        gm::g_u4.n_in = 4096;
    }} else if (std::strcmp(mode, "not_valid") == 0) {{
        g_pending_ph128.valid = false;
    }} else if (std::strcmp(mode, "mismatch_x") == 0) {{
        x = &dummy_x2;
    }} else if (std::strcmp(mode, "mismatch_stream") == 0) {{
        e.st_ = reinterpret_cast<void*>(0xDD00);
    }} else if (std::strcmp(mode, "rej_dump") == 0) {{
        e.opt_.dump = true;
    }} else if (std::strcmp(mode, "rej_xq_half") == 0) {{
        xq_is_half = true;
    }} else if (std::strcmp(mode, "rej_rows_per_x") == 0) {{
        rows_per_x = 123;
    }} else if (std::strcmp(mode, "rej_null_q8") == 0) {{
        g_pending_ph128.q8 = nullptr;
    }} else if (std::strcmp(mode, "rej_rows_mismatch") == 0) {{
        g_pending_ph128.rows = 2;
    }} else if (std::strcmp(mode, "rej_nin_mismatch") == 0) {{
        g_pending_ph128.n_in = 4096;
    }} else if (std::strcmp(mode, "rej_no_u4") == 0) {{
        gm::g_has_u4 = false;
    }} else if (std::strcmp(mode, "rej_bad_u4_nin") == 0) {{
        gm::g_u4.n_in = 1024;
    }} else if (std::strcmp(mode, "rej_smooth") == 0) {{
        gm::g_u4.smooth_off = 64;
    }} else if (std::strcmp(mode, "rej_asym") == 0) {{
        gm::g_u4.asym_group = 128;
    }} else if (std::strcmp(mode, "rej_is_u3") == 0) {{
        gm::g_u4.is_u3 = true;
    }} else if (std::strcmp(mode, "rej_rows_0") == 0) {{
        rows = 0; g_pending_ph128.rows = 0;
    }} else if (std::strcmp(mode, "rej_rows_17") == 0) {{
        rows = 17; g_pending_ph128.rows = 17;
    }} else if (std::strcmp(mode, "rej_backend_false") == 0) {{
        gm::g_backend_ret = false;
    }} else {{
        return 3;
    }}

    const char* res = run_lin_raw_ph128(&e, w, x, y, rows, xq_is_half, rows_per_x);
    std::printf("%s valid=%d backend=%d inv_xn=%d\\n",
                res, int(g_pending_ph128.valid), gm::g_backend_calls, g_inv_xn_calls);
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def _run_r5_ph128_checks(self, exe: Path) -> List[str]:
        errs: List[str] = []
        # (mode, expect_abort, expected_stdout_if_no_abort)
        cct = [
            ("ok_non_xn",         False, "HANDLED valid=0 backend=1 inv_xn=0"),
            ("ok_xn",             False, "HANDLED valid=0 backend=1 inv_xn=1"),
            ("ok_n4096_r16",      False, "HANDLED valid=0 backend=1 inv_xn=0"),
            ("not_valid",         False, "FALLTHROUGH valid=0 backend=0 inv_xn=0"),
            ("mismatch_x",        False, "FALLTHROUGH valid=0 backend=0 inv_xn=0"),
            ("mismatch_stream",   False, "FALLTHROUGH valid=0 backend=0 inv_xn=0"),
            # All matched (expected_x == x && stream == st) rejections MUST abort fail-closed!
            ("rej_dump",          True,  ""),
            ("rej_xq_half",       True,  ""),
            ("rej_rows_per_x",    True,  ""),
            ("rej_null_q8",       True,  ""),
            ("rej_rows_mismatch", True,  ""),
            ("rej_nin_mismatch",  True,  ""),
            ("rej_no_u4",         True,  ""),
            ("rej_bad_u4_nin",    True,  ""),
            ("rej_smooth",        True,  ""),
            ("rej_asym",          True,  ""),
            ("rej_is_u3",         True,  ""),
            ("rej_rows_0",        True,  ""),
            ("rej_rows_17",       True,  ""),
            ("rej_backend_false", True,  ""),
        ]
        for mode, exp_abort, exp_out in cct:
            r = subprocess.run([str(exe), mode], capture_output=True, text=True)
            if exp_abort:
                if r.returncode != -signal.SIGABRT:
                    errs.append(f"PH128_{mode}: expected SIGABRT (-6), got rc={r.returncode} out={r.stdout!r}")
                elif not r.stderr.strip():
                    errs.append(f"PH128_{mode}: expected non-empty diagnostic on stderr")
            else:
                if r.returncode != 0 or r.stdout.strip() != exp_out:
                    errs.append(f"PH128_{mode}: expected rc=0 out={exp_out!r}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
        return errs

    def test_r5_lin_raw_ph128_poka_yoke_cct(self) -> None:
        exe = self._compile_r5_ph128_harness(self.seams_src, "r5_ph128")
        errs = self._run_r5_ph128_checks(exe)
        self.assertEqual(errs, [], "R5 failures:\n  " + "\n  ".join(errs))

    # -------------------------------------------------------------------------
    # [R6] Adversarial Single-Fault Static + Live-Compiled Dynamic Mutation Matrix
    # -------------------------------------------------------------------------
    def test_r6a_static_mutation_kill_matrix(self) -> None:
        # Baseline must pass static audit first (prevents false-green kill matrix against unimplemented code)
        base_errs = audit_static_contract(self.seams_src)
        self.assertEqual(base_errs, [], "Baseline failed static audit before mutation matrix:\n  " + "\n  ".join(base_errs))

        def mutate_sub(src: str, pat: str, repl: str, name: str) -> str:
            out, cnt = re.subn(pat, repl, src, count=1, flags=re.S)
            self.assertGreaterEqual(cnt, 1, f"Mutant {name} failed to inject (anchor not found)")
            return out

        mutants: List[Tuple[str, str, str]] = [
            (
                "SM01_U3_ON_DEFAULT_ON",
                mutate_sub(
                    self.seams_src,
                    r"(u3_experts_on\s*=\s*\[\]\s*\{[^}]*?)return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;",
                    r"\1return !(v && v[0] == '0');",
                    "SM01",
                ),
                "R2_LEGACY_U3_ON",
            ),
            (
                "SM02_U3_MAIN_PREFIX_SHORTCUT",
                mutate_sub(
                    self.seams_src,
                    r'(u3_experts_main_only\s*=\s*\[\]\s*\{[^}]*?)std::strcmp\s*\(\s*v\s*,\s*"main"\s*\)\s*==\s*0',
                    r"\1v[0] == 'm'",
                    "SM02",
                ),
                "R2_LEGACY_U3_MAIN_EXACT",
            ),
            (
                "SM03_AUTO_BLK40_UNPROTECTED",
                mutate_sub(
                    self.seams_src,
                    r"(const\s+bool\s+want_u3\s*=\s*u3_eligible\s*&&\s*)\([^;]*?u3_experts_auto[^;]*?\);",
                    r"\1(u3_experts_on || (u3_experts_auto && layer_low_bpw) || (u3_experts_main_only && il < e->n_layer_));",
                    "SM03",
                ),
                "R2_BLK40_U4_LOCK",
            ),
            (
                "SM04_AUTO_ONLY_GU_TYPE",
                mutate_sub(
                    self.seams_src,
                    r"musa_gguf_type_bpw_le_3p5\s*\(\s*L\.d_type\s*\)",
                    "true",
                    "SM04",
                ),
                "R2_CONSERVATIVE_AND",
            ),
            (
                "SM05_DRW2_M2_WKEY_COLLISION",
                mutate_sub(
                    self.seams_src,
                    r"(sym_pp_draft_rows2_2step_dev_embed_argmax.*?wkey\.push_back\s*\(\s*)0x[0-9a-fA-F]+(\s*\))",
                    r"\g<1>0x44525733\2",
                    "SM05",
                ),
                "R3_DRW2_M2_WKEY_COLLISION",
            ),
            (
                "SM06_DRW2_M2_SRC_AT_ROW_1",
                mutate_sub(
                    self.seams_src,
                    r"(sym_pp_draft_rows2_2step_dev_embed_argmax.*?sym_pp_exec_draft_step1_in_graph\s*\([^;]*?,\s*(?:/\*[^*]*\*/\s*)?)2(\s*,)",
                    r"\g<1>1\2",
                    "SM06",
                ),
                "R3_DRW2_M2_SRC_AT_ROW2",
            ),
            (
                "SM07_EARLY_EXIT_HARDCODE_2U",
                mutate_sub(
                    self.seams_src,
                    r"(if\s*\(\s*!st1_nxt_ok\s*\)\s*\{\s*if\s*\(\s*drw2_ok[^)]*\)\s*\{)[^}]*?(?:if\s*\(\s*drw2_kept\s*==\s*2\s*\)\s*\{[^}]*\}\s*else\s*\{[^}]*\})",
                    r"\1 copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_, nullptr, nullptr, 0, st1);",
                    "SM07",
                ),
                "R4_EARLY_EXIT_HARDCODED_2U",
            ),
            (
                "SM08_PH128_REMOVE_ABORT",
                mutate_sub(
                    self.seams_src,
                    r"(if\s*\(\s*g_pending_ph128\.valid\s*\)\s*\{.*?)(?:std::)?abort\s*\(\s*\)\s*;",
                    r"\1/* muted abort */ (void)0;",
                    "SM08",
                ),
                "R5_PH128_ABORT",
            ),
        ]

        for mname, msrc, expected_rule_prefix in mutants:
            with self.subTest(mutant=mname):
                merrs = audit_static_contract(msrc)
                self.assertTrue(
                    any(e.startswith(expected_rule_prefix) for e in merrs),
                    f"Mutant {mname} SURVIVED (expected rule `{expected_rule_prefix}*`, got {merrs})",
                )

    def test_r6b_dynamic_compiled_mutation_kill_matrix(self) -> None:
        # Ensure live baseline passes before running compiled mutants
        self.assertEqual(audit_static_contract(self.seams_src), [], "Baseline must be green before dynamic mutants")

        def replace_in_fn(src: str, fn_name: str, pat: str, repl: str, mname: str) -> str:
            fn = extract_function(src, fn_name)
            self.assertIsNotNone(fn, f"{mname}: could not find `{fn_name}`")
            assert fn is not None
            mut_fn, cnt = re.subn(pat, repl, fn, count=1, flags=re.S)
            self.assertGreaterEqual(cnt, 1, f"{mname}: pattern failed to match inside `{fn_name}`")
            return src.replace(fn, mut_fn, 1)

        # DM01: musa_u3_experts_auto_enabled silently returns false on invalid env instead of aborting
        dm01 = replace_in_fn(self.seams_src, "musa_u3_experts_auto_enabled",
                             r"(?:std::)?abort\s*\(\s*\)\s*;", "return false;", "DM01")
        exe01 = self._compile_r1_env_and_bpw_harness(dm01, "dm01_env")
        self.assertTrue(self._run_r1_env_and_bpw_checks(exe01), "DM01 survived!")

        # DM02: musa_u3_experts_auto_enabled accepts sloppy prefix `v[0] == 'a'`
        dm02 = replace_in_fn(self.seams_src, "musa_u3_experts_auto_enabled",
                             r'std::strcmp\s*\(\s*v\s*,\s*"auto"\s*\)\s*==\s*0',
                             "v[0] == 'a'", "DM02")
        exe02 = self._compile_r1_env_and_bpw_harness(dm02, "dm02_env_prefix")
        self.assertTrue(self._run_r1_env_and_bpw_checks(exe02), "DM02 survived!")

        # DM03: musa_gguf_type_bpw_le_3p5 uses float division (caught by 70000001/160000000 FP32 rounding trap!)
        dm03 = replace_in_fn(self.seams_src, "musa_gguf_type_bpw_le_3p5",
                             r"return\s+\([^;]*\)\s*<=\s*\([^;]*\)\s*;",
                             "return (float(b) * 8.0f / float(v)) <= 3.5f;", "DM03")
        exe03 = self._compile_r1_env_and_bpw_harness(dm03, "dm03_bpw_float")
        errs03 = self._run_r1_env_and_bpw_checks(exe03)
        self.assertTrue(any("fp32_rounding_trap" in e for e in errs03), f"DM03 not killed by fp32_rounding_trap: {errs03}")

        # DM04: musa_gguf_type_bpw_le_3p5 uses strict `<` instead of `<=` (caught by exact 3.500 bpw!)
        dm04 = replace_in_fn(self.seams_src, "musa_gguf_type_bpw_le_3p5",
                             r"(return\s+\([^;]*\)\s*)<=(\s*\([^;]*\)\s*;)",
                             r"\1<\2", "DM04")
        exe04 = self._compile_r1_env_and_bpw_harness(dm04, "dm04_bpw_lt")
        errs04 = self._run_r1_env_and_bpw_checks(exe04)
        self.assertTrue(any("exact_3p5" in e for e in errs04), f"DM04 not killed by exact_3p5: {errs04}")

        # DM04B: musa_fill_expert_cache omits L.u_type in conservative AND (caught dynamically by mixed_41 blk.2!)
        dm04b, c04b = re.subn(r"musa_gguf_type_bpw_le_3p5\s*\(\s*L\.u_type\s*\)", "true", self.seams_src, count=1)
        self.assertEqual(c04b, 1, "DM04B failed to mutate L.u_type")
        exe04b = self._compile_r2_plan_harness(dm04b, "dm04b_drop_u_type")
        env_auto = os.environ.copy()
        env_auto.pop("HERD_MUSA_U4_RESERVE_MIB", None)
        env_auto["HERD_MUSA_U3_EXPERTS"] = "auto"
        r04b = subprocess.run([str(exe04b), "mixed_41", "2048", "512", "24000"], env=env_auto, capture_output=True, text=True)
        self.assertEqual(r04b.returncode, 0)
        kv04b = dict(tok.split("=") for tok in r04b.stdout.strip().split())
        self.assertNotEqual(int(kv04b["u3"]), 35, f"DM04B survived (expected blk.2 U4 violation): {r04b.stdout!r}")

        # DM05: DRW2_M2 relaxes `step_cap < 3` to `step_cap < 2` (caught by buf_rows_=4 witness!)
        dm05 = replace_in_fn(self.seams_src, "sym_pp_draft_rows2_2step_dev_embed_argmax",
                             r"step_cap\s*<\s*3", "step_cap < 2", "DM05")
        exe05 = self._compile_r3_drw2_m2_harness(dm05, "dm05_step_cap")
        r05 = subprocess.run([str(exe05)], capture_output=True, text=True)
        self.assertNotEqual(r05.returncode, 0, "DM05 survived!")

        # DM06: tiktok DRW2 partial truncation skips `on_keep_truncate` (caught by wlen=3, kept=2!)
        n2_ext = extract_tiktok_n2_body(self.seams_src)
        self.assertIsNotNone(n2_ext)
        assert n2_ext is not None
        _, n2_body = n2_ext
        mut_n2_06, c06 = re.subn(r"e1->on_keep_truncate\s*\([^;]*\)\s*;", "(void)0;", n2_body)
        if c06 == 0:
            # Maybe `on_keep_truncate` is inside a helper declared before `else if (N == 2)`
            dm06, c06 = re.subn(
                r"(auto\s+\w*(?:drw2|trunc)\w*\s*=.*?)(e1->on_keep_truncate\s*\([^;]*\)\s*;)",
                r"\1(void)0;",
                self.seams_src, count=1, flags=re.S,
            )
            self.assertGreaterEqual(c06, 1, "DM06 failed to locate DRW2 on_keep_truncate")
        else:
            dm06 = self.seams_src.replace(n2_body, mut_n2_06, 1)
        exe06 = self._compile_r4_tiktok_state_machine(dm06, "dm06_skip_trunc")
        r06 = subprocess.run([str(exe06)], capture_output=True, text=True)
        self.assertNotEqual(r06.returncode, 0, "DM06 survived!")

        # DM07: tiktok DRW2 removes `use_pingpong` guard (caught by pp=1, wlen=3, kept=2!)
        dm07_body, c07 = re.subn(r"!\s*use_pingpong", "true", n2_body)
        self.assertGreaterEqual(c07, 1, "DM07 failed to locate `!use_pingpong` guard in N==2 block")
        dm07 = self.seams_src.replace(n2_body, dm07_body, 1)
        exe07 = self._compile_r4_tiktok_state_machine(dm07, "dm07_pingpong")
        r07 = subprocess.run([str(exe07)], capture_output=True, text=True)
        self.assertNotEqual(r07.returncode, 0, "DM07 survived!")

        # DM08: lin_raw g_pending_ph128 silently falls through instead of aborting
        ph_blk = extract_lin_raw_ph128_block(self.seams_src)
        self.assertIsNotNone(ph_blk)
        assert ph_blk is not None
        mut_ph, c08 = re.subn(r"(?:std::)?abort\s*\(\s*\)\s*;", "(void)0;", ph_blk)
        self.assertGreaterEqual(c08, 1, "DM08 failed to locate abort() in g_pending_ph128 block")
        dm08 = self.seams_src.replace(ph_blk, mut_ph, 1)
        exe08 = self._compile_r5_ph128_harness(dm08, "dm08_ph128_no_abort")
        self.assertTrue(self._run_r5_ph128_checks(exe08), "DM08 survived!")

        # DM09: Early-exit hn_[0] restore hardcodes 2u * hc_dim_ (caught dynamically by kept_cur==3 early_exit!)
        dm09, c09 = re.subn(
            r"size_t\s*\(\s*drw2_kept\s*\)\s*\*\s*size_t\s*\(\s*q4_1->hc_dim_\s*\)",
            "2u * size_t(q4_1->hc_dim_)",
            self.seams_src,
        )
        self.assertGreaterEqual(c09, 2, "DM09 failed to locate both drw2_kept early-exit restores")
        exe09 = self._compile_r4_tiktok_state_machine(dm09, "dm09_early_exit_2u")
        r09 = subprocess.run([str(exe09)], capture_output=True, text=True)
        self.assertNotEqual(r09.returncode, 0, "DM09 survived!")

        # DM10: Partial-truncation skips join_drw2_truncate (caught by causal st1_copy happens-before tracker!)
        dm10_body, c10 = re.subn(r"join_drw2_truncate\s*\([^;]*\)\s*;", "(void)0;", n2_body)
        self.assertGreaterEqual(c10, 1, "DM10 failed to locate join_drw2_truncate")
        dm10 = self.seams_src.replace(n2_body, dm10_body, 1)
        exe10 = self._compile_r4_tiktok_state_machine(dm10, "dm10_no_join_copy")
        r10 = subprocess.run([str(exe10)], capture_output=True, text=True)
        self.assertNotEqual(r10.returncode, 0, "DM10 survived!")


if __name__ == "__main__":
    unittest.main()
