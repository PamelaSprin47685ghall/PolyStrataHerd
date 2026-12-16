#!/usr/bin/env python3
"""Adversarial QA verification suite for Wave X42-B (`features/grouped-moe/src/seams.cpp`).

Covers the Single-GPU Whole-Pass Seam + Single-GPU U3 VRAM Load Trimming contracts via
Constrained Combinatorial Testing (CCT) and Algorithm G axis coordinates, compiling
live-extracted C++20 slices from `seams.cpp` under UBSan:

  Ordered Requirements (N = 6, precedence-preserving):
    R1: Fail-closed env switches `musa_single_gpu_fastpath_enabled()`
        (`HERD_MUSA_SINGLE_GPU_FAST`, default ON) and `musa_single_gpu_trim_prompt_enabled()`
        (`HERD_MUSA_SINGLE_GPU_TRIM_PROMPT`, default ON). Illegal values MUST diagnose the
        exact env var name on `stderr` and terminate via `std::abort()`.
    R2: Admission predicate `musa_single_gpu_can_take(const Engine* e, int n)` exact conjunction
        across all 14 preconditions (env, non-null, !split_, !next_, device in {0,1}, Qwen4,
        all_cached, !dump, batch_heads, !tail_by_rows, carry_rows==0, defer_rank<0, st_!=null,
        1 <= n <= min(32, rows_)) without requiring dual-GPU `sym_pp_is_ready()`.
    R3: Single-GPU Whole-Pass executors (`musa_single_gpu_step3`, `musa_single_gpu_eval`,
        `musa_single_gpu_window`) + dual-GPU Chesterton's fences:
          - Dedicated `0x53475000` (`'SGP\\0'`) wkey namespace (0 collision with dual-GPU/DRW);
          - Graph capture/replay routed through `sym_pp_exec_graph` LRU (never raw `step_passes_`);
          - Per-layer `g_allow_defer_moe_combine` safety guard (`!is_df2_tap && !opt_.dump &&`
            `!blocks_[nxt].has_ple` on interior layers, allowed on last layer, restored on exit);
          - Strict post-loop causal order:
              `output_rows(0, n, e->xn_)` < `flush_pending_moe_combine()`
              < (`draft && draft_h_from_residual && hn_` D2D `r_ -> hn_ + dh`)
              < `sym_pp_gpu1_tail_logits(..., split_lmhead=false)`;
          - `window(t)` bounds `t in [2..8]`, `sym_pp_window_moe_layer` reuse (including
            `t * n_used > card_rows()` chunking), rejection of `image_at`/`fuse_draft_`/missing
            `snap_`, state maintenance (`pos_`, `on_eval_done`, `draft_rows`, `want_fast_picks`);
          - Dual-GPU `musa_sym_pp_{step3,eval,window}` guards intact; single-GPU hook placed
            only before fallback to `original_sym_*`.
    R4: `musa_fill_expert_cache` single-GPU U3 adaptive reserve + `l3b` Chesterton's fence:
          - Literal `int default_res = 2400;` preserved verbatim;
          - Only when `!has_env && !has_cli && !e->split_ && !e->next_ && u3_layers > 0 &&`
            `need_total > budget && musa_single_gpu_fastpath_enabled()` may budget widen using
            safe floor `single_floor = (batch >= 4 ? 640 : 512)` (>= 2 * kMinReserveMib) with
            `stderr` diagnostic; never overrides explicit env/CLI, dual-card, pure-U4, or disabled env.
    R5: `musa_engine_load` single-GPU U3 load slimming:
          - Only when `!split_ && !next_ && Qwen4 && fastpath_enabled && U3 active &&`
            `0 < total_b <= 18 GiB`: `stage_mib == 0 -> 1` (never clobbers explicit non-zero) and
            `trim_prompt && draft && batch > 0 && prompt_batch > 256 -> 256` (never alters
            `<=256`, `!draft`, `batch==0`, or `TRIM_PROMPT=0`); dual-GPU `sym_tp2` path intact.
    R6: Adversarial single-fault static (6) + live-compiled dynamic (12) mutation kill matrix
        (18 mutants total, 100% kill target).

Pure local CPU + `g++ -std=c++20` (UBSan); zero GPU required.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS_PATH = ROOT / "features/grouped-moe/src/seams.cpp"
QUANT_INCLUDE = ROOT / "third_party/upstream/engine/include"
QUANT_SRC_DIR = ROOT / "third_party/upstream/engine/src/quant"
QUANT_TYPES_CPP = QUANT_SRC_DIR / "types.cpp"

ENV_FAST = "HERD_MUSA_SINGLE_GPU_FAST"
ENV_TRIM = "HERD_MUSA_SINGLE_GPU_TRIM_PROMPT"
ENV_U3 = "HERD_MUSA_U3_EXPERTS"
ENV_RES = "HERD_MUSA_U4_RESERVE_MIB"

SGP_WKEY_BASE = 0x53475000
FORBIDDEN_WKEY_BASES = {
    0x53594D00,  # dual-GPU SYM stage0/1/window/packed
    0x53505000,  # dual-GPU SPP
    0x44525700,  # DRW2/3/4/5/6
    0x44524600,  # DRF2/3
    0x54503200,  # TP2
}


# =============================================================================
# Lexer-Aware C++ Source Extraction Utilities (DRY, comment/string safe)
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


def extract_function(
    src: str,
    name: str,
    ret_pat: str = r"(?:static\s+|inline\s+|constexpr\s+)*(?:bool|void|int|size_t)",
) -> Optional[str]:
    pat = re.compile(rf"(?:^|\n)([ \t]*{ret_pat}\s+{re.escape(name)}\s*\()", re.M)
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


def extract_all_matching_functions(src: str, name_pat: str) -> List[Tuple[str, str]]:
    """Extract all free functions matching `name_pat` in source order."""
    pat = re.compile(
        rf"(?:^|\n)([ \t]*(?:template\s*<[^;{{}}]+>\s*)?"
        rf"(?:static\s+|inline\s+|constexpr\s+)*"
        rf"(?:bool|void|int|size_t|uint\d+_t|int\d+_t)\s+"
        rf"({name_pat})\s*\()",
        re.M,
    )
    found: List[Tuple[str, str]] = []
    seen = set()
    for m in pat.finditer(src):
        fname = m.group(2)
        if fname in seen:
            continue
        start = m.start(1)
        lp = src.find("(", m.start(2))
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
        seen.add(fname)
        found.append((fname, src[start : rb + 1]))
    return found


def count_fn_params(fn_code: str) -> int:
    lp = fn_code.find("(")
    if lp < 0:
        return -1
    rp = find_matching_delim(fn_code, lp, "(", ")")
    if rp < 0:
        return -1
    inner = fn_code[lp + 1 : rp].strip()
    if not inner or inner == "void":
        return 0
    depth = 0
    count = 1
    for ch in inner:
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def extract_fill_reserve_section(src: str) -> Optional[str]:
    """Extract `musa_fill_expert_cache` from `u3_experts_on` through `e->reserve_mib_ = res_mib;`."""
    fn = extract_function(src, "musa_fill_expert_cache", ret_pat=r"(?:static\s+|inline\s+)*void")
    if not fn:
        return None
    start = fn.find("static const bool u3_experts_on")
    if start < 0:
        return None
    end_marker = "e->reserve_mib_ = res_mib;"
    end = fn.find(end_marker, start)
    if end < 0:
        return None
    return fn[start : end + len(end_marker)]


def compile_cpp(
    tmp_dir: Path,
    name: str,
    code: str,
    extra_srcs: Sequence[Path] = (),
    extra_includes: Sequence[Path] = (),
) -> Path:
    src_path = tmp_dir / f"{name}.cpp"
    exe_path = tmp_dir / name
    src_path.write_text(code, encoding="utf-8")
    cmd = [
        "g++", "-std=c++20", "-O1", "-g",
        "-fsanitize=undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra",
        "-Wno-unused-parameter", "-Wno-unused-variable",
        "-Wno-unused-function", "-Wno-unused-but-set-variable",
        "-Wno-missing-field-initializers",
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
            f"STDERR:\n{res.stderr[:2600]}\nSTDOUT:\n{res.stdout[:800]}"
        )
    return exe_path


def find_calls(code: str, fn_name: str) -> List[str]:
    """Return raw argument lists for every call `fn_name(...)`."""
    out: List[str] = []
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        lp = m.end() - 1
        rp = find_matching_delim(code, lp, "(", ")")
        if rp >= 0:
            out.append(code[lp + 1 : rp])
    return out


def split_top_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str: Optional[str] = None
    i = 0
    while i < len(arg_str):
        c = arg_str[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < len(arg_str):
                cur.append(arg_str[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = None
        else:
            if c in ('"', "'"):
                in_str = c
                cur.append(c)
            elif c in "([{<":
                depth += 1
                cur.append(c)
            elif c in ")]}>":
                depth = max(0, depth - 1)
                cur.append(c)
            elif c == "," and depth == 0:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


# =============================================================================
# Static Contract Auditor (reused by live tests AND static mutation kill matrix)
# =============================================================================

def audit_static_contract(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)

    def add(rule: str, msg: str) -> None:
        errs.append(f"{rule}: {msg}")

    # ---- R1: Fail-closed env switches ----
    for fn_name, env_name in (
        ("musa_single_gpu_fastpath_enabled", ENV_FAST),
        ("musa_single_gpu_trim_prompt_enabled", ENV_TRIM),
    ):
        fn = extract_function(clean, fn_name)
        if fn is None:
            add(f"R1_{fn_name.upper()}_MISSING", f"Missing `{fn_name}()` in seams.cpp")
        else:
            if f'"{env_name}"' not in fn:
                add("R1_ENV_NAME", f"`{fn_name}` must read `{env_name}`")
            if "abort(" not in fn or "stderr" not in fn:
                add("R1_ENV_FAILCLOSED", f"`{fn_name}` must diagnose on stderr and call std::abort()")

    # ---- R2: Admission predicate ----
    fn_can = extract_function(clean, "musa_single_gpu_can_take")
    if fn_can is None:
        add("R2_CAN_TAKE_MISSING", "Missing `musa_single_gpu_can_take(const Engine*, int)`")
    else:
        for tok in ("musa_single_gpu_fastpath_enabled", "split_", "next_", "device_", "Qwen4",
                    "all_cached", "dump", "batch_heads", "tail_by_rows", "carry_rows", "defer_rank", "st_", "rows_"):
            if tok not in fn_can:
                add("R2_CAN_TAKE_PRED", f"`musa_single_gpu_can_take` missing check for `{tok}`")
        if "sym_pp_is_ready" in fn_can:
            add("R2_CAN_TAKE_NO_P2P", "`musa_single_gpu_can_take` must NOT depend on dual-GPU `sym_pp_is_ready()`")

    # ---- R3: Single-GPU Whole-Pass executors + Dual-GPU Chesterton's fences ----
    sgp_fns = extract_all_matching_functions(clean, r"musa_single_gpu_\w+")
    sgp_map = dict(sgp_fns)
    for req_fn in ("musa_single_gpu_step3", "musa_single_gpu_eval", "musa_single_gpu_window"):
        if req_fn not in sgp_map:
            add(f"R3_{req_fn.upper()}_MISSING", f"Missing `{req_fn}` in seams.cpp")

    exec_blob = "\n".join(
        code for name, code in sgp_fns
        if name not in ("musa_single_gpu_fastpath_enabled", "musa_single_gpu_trim_prompt_enabled", "musa_single_gpu_can_take")
    )
    if exec_blob:
        if not re.search(r"0x534750[0-9A-Fa-f]{2}\b", exec_blob):
            add("R3_SGP_WKEY_NS", "Single-GPU executors must use dedicated `0x53475000` ('SGP\\0') wkey namespace")
        for hx in re.findall(r"0x[0-9A-Fa-f]{8}\b", exec_blob):
            val = int(hx, 16)
            if (val & 0xFFFFFF00) in FORBIDDEN_WKEY_BASES:
                add("R3_SGP_WKEY_COLLISION", f"Single-GPU wkey {hx} collides with dual-GPU/DRW namespace")

        # Every single-GPU pass executor that runs layers/output_rows MUST route through sym_pp_exec_graph LRU!
        pass_execs = [
            (name, code) for name, code in sgp_fns
            if "output_rows(" in code
        ]
        if not pass_execs or "sym_pp_exec_graph(" not in exec_blob:
            add("R3_USE_LRU_GRAPH", "Single-GPU pass must execute via `sym_pp_exec_graph` LRU, never raw `step_passes_`")
        else:
            for pname, pcode in pass_execs:
                if "sym_pp_exec_graph(" not in pcode:
                    add("R3_USE_LRU_GRAPH", f"`{pname}` bypasses `sym_pp_exec_graph` LRU")
        if "step_passes_[" in exec_blob:
            add("R3_RAW_STEP_PASSES_FORBIDDEN", "Single-GPU pass must NOT bypass LRU via raw `step_passes_[...]`")

        # Single-GPU MUST NEVER pass split_lmhead = true to sym_pp_gpu1_tail_logits!
        tail_calls = find_calls(exec_blob, "sym_pp_gpu1_tail_logits")
        if not tail_calls:
            add("R3_TAIL_LOGITS_MISSING", "Single-GPU pass must call `sym_pp_gpu1_tail_logits`")
        else:
            for c_args in tail_calls:
                parts = split_top_args(c_args)
                if len(parts) >= 7:
                    if parts[6] != "false":
                        add("R3_SPLIT_LMHEAD_MUST_BE_FALSE",
                            f"Single-GPU `sym_pp_gpu1_tail_logits` split_lmhead arg must be `false`, got `{parts[6]}`")

        # Window must reuse sym_pp_window_moe_layer for chunked `t * n_used > card_rows()` safety
        win_code = sgp_map.get("musa_single_gpu_window", "")
        if "sym_pp_window_moe_layer(" not in exec_blob:
            add("R3_WINDOW_MOE_LAYER_REUSE", "Single-GPU window must reuse `sym_pp_window_moe_layer`")

        # Post-loop causal order check in source: output_rows -> flush_pending_moe_combine -> tail_logits
        for anchor_tok in ("output_rows(", "flush_pending_moe_combine(", "g_allow_defer_moe_combine", "has_ple", "df2_tap_slot_"):
            if anchor_tok not in exec_blob:
                add("R3_PASS_INVARIANT_TOKEN", f"Single-GPU executor missing required invariant `{anchor_tok}`")

        if "cudaSetDevice(1)" in exec_blob:
            add("R3_NO_HARDCODED_DEV1", "Single-GPU executor must use `e->device_`, NEVER hardcoded `cudaSetDevice(1)`")

    # Dual-GPU Chesterton's fences in musa_sym_pp_{step3,eval,window}
    for dual_fn, sgp_call, orig_call, dual_guard in (
        ("musa_sym_pp_step3", "musa_single_gpu_step3", "original_sym_step3", "sym_pp_can_take_pair"),
        ("musa_sym_pp_eval", "musa_single_gpu_eval", "original_sym_eval", "sym_pp_can_take_pair"),
        ("musa_sym_pp_window", "musa_single_gpu_window", "original_sym_window", "sym_pp_can_take_pair"),
    ):
        dfn = extract_function(clean, dual_fn, ret_pat=r"(?:static\s+|inline\s+)*void")
        if dfn is None:
            add(f"R3_DUAL_{dual_fn.upper()}_MISSING", f"Missing `{dual_fn}`")
            continue
        p_dual = dfn.find(dual_guard)
        p_sgp = dfn.find(sgp_call)
        p_orig = dfn.find(orig_call)
        if p_dual < 0:
            add("R3_DUAL_GUARD_BROKEN", f"`{dual_fn}` lost dual-GPU `{dual_guard}` Chesterton's fence")
        if p_sgp < 0:
            add("R3_HOOK_MISSING", f"`{dual_fn}` missing single-GPU hook `{sgp_call}`")
        elif p_dual >= 0 and p_sgp < p_dual:
            add("R3_HOOK_BEFORE_DUAL_GUARD",
                f"`{dual_fn}` must NOT hook `{sgp_call}` ahead of dual-GPU `{dual_guard}` path")
        if p_sgp >= 0 and p_orig >= 0 and p_sgp > p_orig:
            add("R3_HOOK_AFTER_FALLBACK", f"`{dual_fn}` hooks `{sgp_call}` after `{orig_call}` fallback")

    # ---- R4: musa_fill_expert_cache default_res=2400 fence + single-GPU U3 adaptive reserve ----
    fill_fn = extract_function(clean, "musa_fill_expert_cache", ret_pat=r"(?:static\s+|inline\s+)*void")
    if fill_fn is None:
        add("R4_FILL_MISSING", "Missing `musa_fill_expert_cache`")
    else:
        if not re.search(r"\bint\s+default_res\s*=\s*2400\s*;", fill_fn):
            add("R4_DEFAULT_RES_2400_LOCK",
                "`musa_fill_expert_cache` MUST preserve literal `int default_res = 2400;` (l3b R6 fence)")
        if "musa_single_gpu_fastpath_enabled()" not in fill_fn:
            add("R4_FILL_SINGLE_GPU_GATE",
                "`musa_fill_expert_cache` missing `musa_single_gpu_fastpath_enabled()` single-GPU U3 reserve gate")
        if "640" not in fill_fn or "512" not in fill_fn:
            add("R4_FILL_FLOOR_CONSTS",
                "`musa_fill_expert_cache` missing single-GPU safe floor 640 (batch>=4) / 512 MiB")

    # ---- R5: musa_engine_load single-GPU U3 load slimming + sym_tp2 fence ----
    load_fn = extract_function(clean, "musa_engine_load", ret_pat=r"(?:static\s+|inline\s+)*void")
    if load_fn is None:
        add("R5_ENGINE_LOAD_MISSING", "Missing `musa_engine_load`")
    else:
        if "sym_tp2_enabled_by_env" not in load_fn:
            add("R5_TP2_FENCE_BROKEN", "`musa_engine_load` must keep dual-GPU `sym_tp2_enabled_by_env` path intact")
        for tok in ("musa_single_gpu_fastpath_enabled", "musa_single_gpu_trim_prompt_enabled",
                    "stage_mib", "prompt_batch", "cudaMemGetInfo"):
            if tok not in load_fn:
                add("R5_ENGINE_LOAD_MISSING_TOK", f"`musa_engine_load` missing `{tok}`")

    return errs


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveX42SingleGpuFastpath(unittest.TestCase):
    seams_raw: str = ""
    seams_clean: str = ""
    tmp_ctx: Optional[tempfile.TemporaryDirectory] = None
    tmp_dir: Optional[Path] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_raw = SEAMS_PATH.read_text(encoding="utf-8")
        cls.seams_clean = strip_cpp_comments(cls.seams_raw)
        cls.tmp_ctx = tempfile.TemporaryDirectory(prefix="herd_x42_sgp_")
        cls.tmp_dir = Path(cls.tmp_ctx.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmp_ctx is not None:
            cls.tmp_ctx.cleanup()

    # -------------------------------------------------------------------------
    # Harness Builders (all compile LIVE-extracted C++20 code under UBSan)
    # -------------------------------------------------------------------------

    def _build_r1_r2_exe(self, src_clean: str, tag: str) -> Path:
        fn_fast = extract_function(src_clean, "musa_single_gpu_fastpath_enabled")
        fn_trim = extract_function(src_clean, "musa_single_gpu_trim_prompt_enabled")
        fn_can = extract_function(src_clean, "musa_single_gpu_can_take")
        if not (fn_fast and fn_trim and fn_can):
            raise AssertionError(
                f"R1/R2 extraction failed: fast={bool(fn_fast)} trim={bool(fn_trim)} can={bool(fn_can)}"
            )

        code = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace gm {{
static bool g_sym_pp_ready = false;
inline bool sym_pp_is_ready() noexcept {{ return g_sym_pp_ready; }}
}}  // namespace gm

struct Options {{
    bool dump = false;
    int defer_rank = -1;
}};

struct Engine {{
    virtual ~Engine() = default;
    bool split_ = false;
    std::unique_ptr<Engine> next_;
    int device_ = 0;
    Options opt_{{}};
    void* st_ = reinterpret_cast<void*>(0x1000);
    int rows_ = 16;

    bool m_all_cached = true;
    bool m_batch_heads = true;
    bool m_tail_by_rows = false;
    int m_carry_rows = 0;

    bool all_cached() const noexcept {{ return m_all_cached; }}
    bool batch_heads() const noexcept {{ return m_batch_heads; }}
    bool tail_by_rows() const noexcept {{ return m_tail_by_rows; }}
    int carry_rows() const noexcept {{ return m_carry_rows; }}
}};

struct Qwen4 : Engine {{}};

{fn_fast}

{fn_trim}

{fn_can}

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "env_fast") == 0) {{
        std::printf("%d\\n", musa_single_gpu_fastpath_enabled() ? 1 : 0);
        return 0;
    }}
    if (std::strcmp(argv[1], "env_trim") == 0) {{
        std::printf("%d\\n", musa_single_gpu_trim_prompt_enabled() ? 1 : 0);
        return 0;
    }}
    if (std::strcmp(argv[1], "can_take") == 0) {{
        const bool fast_on = musa_single_gpu_fastpath_enabled();
        auto make_ok = []() {{
            auto q = std::make_unique<Qwen4>();
            q->split_ = false;
            q->next_.reset();
            q->device_ = 0;
            q->opt_.dump = false;
            q->opt_.defer_rank = -1;
            q->st_ = reinterpret_cast<void*>(0x2000);
            q->rows_ = 16;
            q->m_all_cached = true;
            q->m_batch_heads = true;
            q->m_tail_by_rows = false;
            q->m_carry_rows = 0;
            return q;
        }};
        auto check = [&](const char* lbl, const Engine* e, int n, bool exp) -> int {{
            const bool got = musa_single_gpu_can_take(e, n);
            if (got != exp) {{
                std::fprintf(stderr, "CAN_TAKE_MISMATCH %s got=%d exp=%d\\n", lbl, int(got), int(exp));
                return 1;
            }}
            return 0;
        }};

        // Distinct positive witnesses across dev={0,1}, rows bounds, and sym_pp_is_ready=false
        gm::g_sym_pp_ready = false;
        {{
            auto q = make_ok();
            if (check("pos_dev0_n1_nop2p", q.get(), 1, fast_on)) return 1;
            q->device_ = 1;
            if (check("pos_dev1_n1_nop2p", q.get(), 1, fast_on)) return 1;
            q->rows_ = 8;
            if (check("pos_exact_rows8", q.get(), 8, fast_on)) return 1;
            q->rows_ = 64;
            if (check("pos_exact_cap32", q.get(), 32, fast_on)) return 1;
        }}
        // Single-factor counterexamples (every gate falsified individually)
        if (check("neg_null", nullptr, 1, false)) return 1;
        {{ auto q = make_ok(); q->split_ = true; if (check("neg_split", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->next_ = std::make_unique<Qwen4>(); if (check("neg_next", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->device_ = -1; if (check("neg_dev_m1", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->device_ = 2; if (check("neg_dev_2", q.get(), 1, false)) return 1; }}
        {{ auto e = std::make_unique<Engine>(); if (check("neg_non_qwen4", e.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->m_all_cached = false; if (check("neg_not_cached", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->opt_.dump = true; if (check("neg_dump", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->m_batch_heads = false; if (check("neg_no_batch_heads", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->m_tail_by_rows = true; if (check("neg_tail_by_rows", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->m_carry_rows = 1; if (check("neg_carry_rows", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->opt_.defer_rank = 0; if (check("neg_defer_rank0", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->opt_.defer_rank = 3; if (check("neg_defer_rank3", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); q->st_ = nullptr; if (check("neg_null_stream", q.get(), 1, false)) return 1; }}
        {{ auto q = make_ok(); if (check("neg_n0", q.get(), 0, false)) return 1; }}
        {{ auto q = make_ok(); if (check("neg_n_neg1", q.get(), -1, false)) return 1; }}
        {{ auto q = make_ok(); q->rows_ = 8; if (check("neg_n_gt_rows", q.get(), 9, false)) return 1; }}
        {{ auto q = make_ok(); q->rows_ = 64; if (check("neg_n_gt_32", q.get(), 33, false)) return 1; }}

        std::printf("CAN_TAKE_ALL_OK\\n");
        return 0;
    }}
    return 2;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def _run_env_table(self, exe: Path, mode: str, env_name: str, other_env: str) -> List[str]:
        errs: List[str] = []
        # Algorithm G Env CCT: 4 legal + 12 adversarial illegal witnesses + cross-env isolation
        cases: List[Tuple[Optional[str], Optional[int], Optional[str]]] = [
            (None, 1, None),
            ("", 1, None),
            ("1", 1, "0"),
            ("0", 0, "1"),
            # Adversarial illegal values (prefix, trailing/leading space, bool strings, numbers)
            ("2", None, None),
            ("-1", None, None),
            ("true", None, None),
            ("false", None, None),
            ("01", None, None),
            ("10", None, None),
            ("00", None, None),
            ("1 ", None, None),
            (" 1", None, None),
            ("0 ", None, None),
            ("abc", None, None),
            ("yes", None, "0"),
        ]
        for val, exp, other_val in cases:
            env = os.environ.copy()
            env.pop(env_name, None)
            env.pop(other_env, None)
            if val is not None:
                env[env_name] = val
            if other_val is not None:
                env[other_env] = other_val
            res = subprocess.run([str(exe), mode], env=env, capture_output=True, text=True)
            if exp is None:
                if res.returncode != -signal.SIGABRT:
                    errs.append(f"{env_name}={val!r}: expected SIGABRT (-6), got rc={res.returncode} out={res.stdout!r}")
                if env_name not in res.stderr:
                    errs.append(f"{env_name}={val!r}: stderr must name {env_name}, got {res.stderr!r}")
            else:
                if res.returncode != 0 or res.stdout.strip() != str(exp):
                    errs.append(f"{env_name}={val!r}: expected {exp}, got rc={res.returncode} out={res.stdout!r} err={res.stderr!r}")
        return errs

    def _build_r3_exec_exe(self, src_clean: str, tag: str) -> Path:
        sgp_fns = extract_all_matching_functions(src_clean, r"musa_single_gpu_\w+")
        sgp_map = dict(sgp_fns)
        for req in ("musa_single_gpu_fastpath_enabled", "musa_single_gpu_can_take",
                    "musa_single_gpu_step3", "musa_single_gpu_eval", "musa_single_gpu_window"):
            if req not in sgp_map:
                raise AssertionError(f"R3 extraction missing `{req}`")

        # Keep exact source order so helper definitions precede callers
        extracted_code = "\n\n".join(code for _, code in sgp_fns)
        n_eval_params = count_fn_params(sgp_map["musa_single_gpu_eval"])
        n_step3_params = count_fn_params(sgp_map["musa_single_gpu_step3"])
        n_win_params = count_fn_params(sgp_map["musa_single_gpu_window"])

        # Adapt eval call wrapper only if signature differs (4-arg vs 2-arg) while keeping contract strict
        if n_eval_params == 4:
            call_eval_expr = "musa_single_gpu_eval(e, tokens, n, want_logits)"
        elif n_eval_params == 2:
            call_eval_expr = "(n == 1 && want_logits ? musa_single_gpu_eval(e, tokens) : false)"
        else:
            raise AssertionError(f"Unexpected musa_single_gpu_eval param count: {n_eval_params}")
        if n_step3_params != 4:
            raise AssertionError(f"Unexpected musa_single_gpu_step3 param count: {n_step3_params}")
        if n_win_params != 3:
            raise AssertionError(f"Unexpected musa_single_gpu_window param count: {n_win_params}")

        code = f"""
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---- Mock CUDA runtime with strict device/memcpy/event causality trace ----
using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind {{
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
}};

struct TraceEvent {{
    int seq = 0;
    std::string kind;
    int arg0 = 0;
    int arg1 = 0;
    bool flag0 = false;
    bool flag1 = false;
    const void* ptr0 = nullptr;
    const void* ptr1 = nullptr;
}};

struct SimState {{
    int cur_dev = 7;  // distinctive initial device to prove prev_dev restore!
    int seq = 0;
    std::vector<int> dev_history;
    std::vector<TraceEvent> events;
    std::vector<int> last_wkey;
    bool last_allow_graph = false;
    int exec_graph_calls = 0;
    int sync_calls = 0;
    int flush_calls = 0;
    int tail_logits_calls = 0;
    bool tail_last_picks = false;
    bool tail_last_eval_dst = false;
    int tail_last_row_off = -1;
    bool tail_last_split_lmhead = true;  // poison true so false must be explicitly passed!
    int tail_last_n = -1;
    bool sym_pp_draft_on = true;
    bool lmhead_fused_on = true;
    bool u3_output_dense = true;

    void reset(int init_dev = 7) {{
        cur_dev = init_dev;
        seq = 0;
        dev_history.clear();
        events.clear();
        last_wkey.clear();
        last_allow_graph = false;
        exec_graph_calls = 0;
        sync_calls = 0;
        flush_calls = 0;
        tail_logits_calls = 0;
        tail_last_picks = false;
        tail_last_eval_dst = false;
        tail_last_row_off = -1;
        tail_last_split_lmhead = true;
        tail_last_n = -1;
    }}
    void log(const char* kind, int a0 = 0, int a1 = 0, bool f0 = false, bool f1 = false,
             const void* p0 = nullptr, const void* p1 = nullptr) {{
        events.push_back(TraceEvent{{++seq, kind, a0, a1, f0, f1, p0, p1}});
    }}
}};

static SimState g_sim;
static thread_local bool g_allow_defer_moe_combine = false;
static thread_local bool g_allow_defer_mulsig = false;

static cudaError_t cudaGetDevice(int* dev) {{
    if (dev) *dev = g_sim.cur_dev;
    return cudaSuccess;
}}
static cudaError_t cudaSetDevice(int dev) {{
    g_sim.cur_dev = dev;
    g_sim.dev_history.push_back(dev);
    return cudaSuccess;
}}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaStreamSynchronize(cudaStream_t st) {{
    ++g_sim.sync_calls;
    g_sim.log("sync", g_sim.cur_dev, 0, false, false, st, nullptr);
    return cudaSuccess;
}}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t st) {{
    g_sim.log(kind == cudaMemcpyDeviceToDevice ? "memcpy_d2d" :
              (kind == cudaMemcpyHostToDevice ? "memcpy_h2d" : "memcpy_d2h"),
              int(bytes), g_sim.cur_dev, false, false, dst, src);
    if (dst && src && bytes > 0 && kind == cudaMemcpyDeviceToDevice) {{
        std::memcpy(dst, src, bytes);
    }}
    return cudaSuccess;
}}

static void flush_pending_moe_combine() {{
    ++g_sim.flush_calls;
    g_sim.log("flush_moe_combine", g_sim.cur_dev);
}}

struct DeferMoeCombineGuard {{
    bool prev_allow;
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept
        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {{
        g_allow_defer_moe_combine = false;
        g_allow_defer_mulsig = true;
    }}
    ~DeferMoeCombineGuard() {{
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = prev_allow;
        g_allow_defer_mulsig = prev_mulsig;
    }}
}};

struct Likeliest {{
    int32_t token = 42;
    float logit = 1.0f;
}};

struct SymFastPicksCtx {{
    bool eligible = false;
    const float* base_ptr = nullptr;
    int vocab = 0;
    int valid_rows = 0;
    const Likeliest* picks_ptr = nullptr;
}};
static thread_local SymFastPicksCtx g_fast_picks{{}};
static inline void sym_fast_picks_clear_window() noexcept {{
    g_fast_picks.base_ptr = nullptr;
    g_fast_picks.vocab = 0;
    g_fast_picks.valid_rows = 0;
    g_fast_picks.picks_ptr = nullptr;
}}

struct SymPpTelemetry {{
    std::atomic<uint64_t> eval_hits{{0}};
    std::atomic<uint64_t> window_hits{{0}};
    std::atomic<uint64_t> step3_hits{{0}};
}};
static SymPpTelemetry& sym_pp_tel() noexcept {{
    static SymPpTelemetry t;
    return t;
}}

static inline bool musa_sym_pp_draft_enabled() noexcept {{ return g_sim.sym_pp_draft_on; }}
static inline bool musa_lmhead_fused_argmax_enabled() noexcept {{ return g_sim.lmhead_fused_on; }}

struct ImmaU4DenseMeta {{
    bool is_u3 = true;
}};

namespace gm {{
static float g_host_r_buf[32 * 4 * 64];
static long long g_host_at_buf[2][64];
static ImmaU4DenseMeta g_u3_meta{{true}};
static ImmaU4DenseMeta g_u4_meta{{false}};

inline bool sym_pp_is_ready() noexcept {{ return false; }}
inline float* sym_pp_host_r(int, size_t) noexcept {{ return g_host_r_buf; }}
inline long long* sym_pp_host_at(int dev, int, size_t) noexcept {{
    return g_host_at_buf[(dev != 0) ? 1 : 0];
}}
inline void sym_pp_wait_h2d_done(int, int) noexcept {{}}
inline void sym_pp_mark_h2d_done(int, int, void*) noexcept {{}}
inline const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* p) noexcept {{
    if (!p) return nullptr;
    return g_sim.u3_output_dense ? &g_u3_meta : &g_u4_meta;
}}
}}  // namespace gm

struct Dev {{
    void* p = reinterpret_cast<void*>(0xDEAD);
    float scale = 1.0f;
}};

struct Layer {{
    bool moe = true;
    bool fixed = true;
    int card = 1;
}};

struct Block {{
    bool has_ple = false;
}};

struct DFlash2Drafter {{
    static constexpr int kMaxRows = 8;
    int n_taps() const {{ return 1; }}
}};

struct Options {{
    bool dump = false;
    int defer_rank = -1;
    bool graphs = true;
    int max_context = 1024;
    int window = 8;
    int batch = 4;
    bool draft = false;
}};

struct SeqState {{
    int64_t pos = 10;
}};

struct Stats {{
    int64_t gpu_experts = 0;
    int64_t tokens = 0;
}};

struct Engine {{
    struct Row {{
        int seq = 0;
        int64_t pos = 0;
        void* extra = nullptr;
    }};
    virtual ~Engine() = default;

    bool split_ = false;
    std::unique_ptr<Engine> next_;
    int device_ = 0;
    Options opt_{{}};
    void* st_ = reinterpret_cast<void*>(0x4000);
    int rows_ = 16;
    int n_embd_ = 16;
    int n_vocab_ = 64;
    int n_used_ = 8;
    int lo_ = 0;
    int hi_ = 4;
    int bound_ = 0;
    int64_t pos_ = 10;
    int64_t ahead_pos_ = -1;
    int32_t ahead_tok_ = -1;
    bool draft_ = false;
    bool fuse_draft_ = false;
    bool fused_draft_ready_ = false;
    bool picks_ = false;
    bool step_picks_ = false;
    bool eval_picks_ = false;
    bool whole_rec_ = false;
    bool recorded_ = false;
    bool prompt_scratch_ = false;
    bool moe_left_ = false;
    const float* moe_left_scale_ = nullptr;
    bool bell_ = false;
    bool bell_defer_ = false;
    bool windowed_ = false;
    unsigned snap_bits_ = 0;
    const int32_t* tok_ = nullptr;
    const Row* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    int wlogits_rows_ = 8;
    int rec_n_ = 16;
    int snap_places_ = 4;
    int win_ = 0;
    int32_t win_tok_[16]{{}};
    Dev output_{{}};
    Stats stats_{{}};

    std::vector<Layer> layers_;
    std::vector<SeqState> seqs_;

    std::vector<float> r_buf_ = std::vector<float>(32 * 4 * 16, 1.0f);
    std::vector<long long> at_buf_ = std::vector<long long>(64, 0);
    std::vector<float> xn_buf_ = std::vector<float>(32 * 16, 0.0f);
    std::vector<float> hn_buf_ = std::vector<float>(32 * 4 * 16, 0.0f);
    std::vector<float> logits_buf_ = std::vector<float>(64, 0.0f);
    std::vector<float> wlogits_buf_ = std::vector<float>(16 * 64, 0.0f);
    std::vector<float> h_logits_buf_ = std::vector<float>(64, 0.0f);
    std::vector<float> h_wlogits_buf_ = std::vector<float>(16 * 64, 0.0f);
    std::vector<Likeliest> d_picks_buf_ = std::vector<Likeliest>(16);
    std::vector<Likeliest> h_picks_buf_ = std::vector<Likeliest>(16);
    std::vector<float> snap_buf_ = std::vector<float>(64, 0.0f);

    float* r_ = nullptr;
    long long* at_ = nullptr;
    float* xn_ = nullptr;
    float* hn_ = nullptr;
    float* logits_ = nullptr;
    float* wlogits_ = nullptr;
    float* h_logits_ = nullptr;
    float* h_wlogits_ = nullptr;
    Likeliest* d_picks_ = nullptr;
    Likeliest* h_picks_ = nullptr;
    float* snap_ = nullptr;
    float* snap_at_ = nullptr;

    // Configurable knobs for CCT
    bool m_all_cached = true;
    bool m_batch_heads = true;
    bool m_tail_by_rows = false;
    int m_carry_rows = 0;
    int m_card_rows = 32;
    int64_t m_image_pos = -1;
    bool m_can_record = true;
    bool m_draft_h_from_res = true;

    void bind_ptrs() {{
        r_ = r_buf_.data();
        at_ = at_buf_.data();
        xn_ = xn_buf_.data();
        hn_ = hn_buf_.data();
        logits_ = logits_buf_.data();
        wlogits_ = wlogits_buf_.data();
        h_logits_ = h_logits_buf_.data();
        h_wlogits_ = h_wlogits_buf_.data();
        d_picks_ = d_picks_buf_.data();
        h_picks_ = h_picks_buf_.data();
        snap_ = snap_buf_.data();
        snap_at_ = snap_buf_.data();
    }}

    bool all_cached() const noexcept {{ return m_all_cached; }}
    bool batch_heads() const noexcept {{ return m_batch_heads; }}
    bool tail_by_rows() const noexcept {{ return m_tail_by_rows; }}
    int carry_rows() const noexcept {{ return m_carry_rows; }}
    int card_rows() const noexcept {{ return m_card_rows; }}
    int sequences() const noexcept {{ return int(seqs_.size()); }}
    int streams() const noexcept {{ return 4; }}
    int draft_h_floats() const noexcept {{ return streams() * n_embd_; }}
    bool draft_h_from_residual() const noexcept {{ return m_draft_h_from_res; }}
    float embed_scale() const noexcept {{ return 1.0f; }}
    int bound() const noexcept {{ return bound_; }}
    int next_layer(int il) const noexcept {{ return il + 1; }}
    bool batched(const Layer&, int) const noexcept {{ return false; }}
    bool can_record(int) const noexcept {{ return m_can_record; }}
    int head_key(int il, int t) const noexcept {{ return il * 100 + t; }}
    unsigned snap_tokens(int t) const noexcept {{ return t > 1 ? ((1u << (t - 1)) - 1u) : 0u; }}
    long long turn(int64_t p) const noexcept {{ return p / 4; }}
    bool image_at(int64_t p) const noexcept {{ return m_image_pos >= 0 && p == m_image_pos; }}

    void end_read() {{ g_sim.log("end_read", device_); }}
    void reset_call() {{}}
    void hold(int s) {{
        if (bound_ >= 0 && bound_ < int(seqs_.size())) seqs_[size_t(bound_)].pos = pos_;
        bound_ = s;
        if (s >= 0 && s < int(seqs_.size())) pos_ = seqs_[size_t(s)].pos;
    }}
    void cover(int64_t upto) {{ g_sim.log("cover", int(upto), device_); }}
    bool input(int32_t tok, int64_t p, float* dst) {{
        for (int i = 0; i < n_embd_; ++i) dst[i] = float(tok + p + i);
        return true;
    }}
    void begin_step(const int32_t*, int n) {{ g_sim.log("begin_step", n, device_); }}
    void layer_head(Layer&, int il, int n) {{ g_sim.log("layer_head", il, n); }}
    void moe_shared(Layer&, int il, int n) {{ g_sim.log("moe_shared", il, n); }}
    void moe_card(Layer&, int il, int n, bool, int, int, bool) {{
        g_sim.log("moe_card", il, n, g_allow_defer_moe_combine);
    }}
    void layer_tail(Layer&, int il, int n) {{
        g_sim.log("layer_tail", il, n, g_allow_defer_moe_combine);
    }}
    void output_rows(int off, int n, float* dst) {{
        g_sim.log("output_rows", off, n, false, false, dst, nullptr);
    }}
    void draft_rows(const int32_t* toks, int from, int n) {{
        g_sim.log("draft_rows", int(pos_), from, (n == 1), false, toks, nullptr);
    }}
    void on_eval_done(int64_t p0, int n) {{
        g_sim.log("on_eval_done", int(p0), n);
    }}
    void shift_rows(int) {{}}
}};

struct Qwen4 : Engine {{
    std::vector<Block> blocks_;
    DFlash2Drafter* df2_ = nullptr;
    std::vector<int> df2_tap_slot_;
}};

static void (*herd_q4_hot_tail_prepare_single)(Engine*, int, int) = [](Engine* e, int s, int) {{
    g_sim.log("hot_tail_single", e->device_, s);
}};
static void (*herd_q4_hot_tail_prepare_batch)(Engine*, const int*, int) = [](Engine* e, const int*, int n) {{
    g_sim.log("hot_tail_batch", e->device_, n);
}};
static void (*herd_q4_hot_tail_mark_hot_ahead)(Engine*, int) = [](Engine* e, int s) {{
    g_sim.log("hot_tail_mark", e->device_, s);
}};

template <class Fn>
static void sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {{
    ++g_sim.exec_graph_calls;
    g_sim.last_wkey = wkey;
    g_sim.last_allow_graph = allow_graph;
    g_sim.log("exec_graph_enter", e->device_, int(wkey.size()), allow_graph);
    work();
    g_sim.log("exec_graph_exit", e->device_);
}}

static void sym_pp_window_moe_layer(Engine* e, Layer& L, int il, int t, bool allow_defer) {{
    const bool chunked = (t * e->n_used_ > e->card_rows());
    g_sim.log("window_moe_layer", il, t, allow_defer, chunked);
    g_allow_defer_moe_combine = allow_defer && !chunked;
    e->moe_shared(L, il, t);
    e->moe_card(L, il, t, false, -1, 0, false);
    e->layer_tail(L, il, t);
    g_allow_defer_moe_combine = false;
}}

static void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst,
                                    cudaStream_t st1, int out_row_off = 0, bool split_lmhead = false) {{
    ++g_sim.tail_logits_calls;
    g_sim.tail_last_n = n;
    g_sim.tail_last_picks = picks;
    g_sim.tail_last_eval_dst = eval_logits_dst;
    g_sim.tail_last_row_off = out_row_off;
    g_sim.tail_last_split_lmhead = split_lmhead;
    g_sim.log("tail_logits", n, out_row_off, picks, split_lmhead, st1,
              eval_logits_dst ? reinterpret_cast<const void*>(1) : nullptr);
}}

{extracted_code}

static std::unique_ptr<Qwen4> make_q4(int dev, bool with_df2) {{
    auto q = std::make_unique<Qwen4>();
    q->device_ = dev;
    q->lo_ = 0;
    q->hi_ = 4;
    q->layers_.resize(4);
    for (auto& L : q->layers_) {{ L.moe = true; L.fixed = true; L.card = 1; }}
    q->blocks_.resize(4);
    q->blocks_[2].has_ple = true;   // Layer 1's next layer has_ple -> Layer 1 MUST disable defer!
    q->df2_tap_slot_ = {{-1, -1, 0, -1}}; // Layer 2 is df2 tap -> when df2_!=null, Layer 2 MUST disable defer!
    static DFlash2Drafter g_df2;
    q->df2_ = with_df2 ? &g_df2 : nullptr;
    q->seqs_.resize(8);
    for (int i = 0; i < 8; ++i) q->seqs_[size_t(i)].pos = 10 + i;
    q->bound_ = 0;
    q->pos_ = 10;
    q->bind_ptrs();
    return q;
}}

static int find_ev(const char* kind, int arg0 = -999999) {{
    for (const auto& ev : g_sim.events) {{
        if (ev.kind == kind && (arg0 == -999999 || ev.arg0 == arg0)) return ev.seq;
    }}
    return -1;
}}

static int find_hn_d2d(const Engine* e) {{
    const float* expected_dst = e->hn_ + size_t(e->draft_h_floats());
    for (const auto& ev : g_sim.events) {{
        if (ev.kind == "memcpy_d2d" && ev.ptr0 == expected_dst && ev.ptr1 == e->r_) return ev.seq;
    }}
    return -1;
}}

static bool verify_defer_map(const char* label, bool with_df2, bool via_win_helper) {{
    // Layer 0 (nxt=1, !has_ple, !tap) -> defer=true
    // Layer 1 (nxt=2, has_ple=true)   -> defer=false
    // Layer 2 (tap when with_df2)     -> defer=(!with_df2)
    // Layer 3 (nxt=4 == hi_, !tap)    -> defer=true
    const bool exp[4] = {{true, false, !with_df2, true}};
    const char* target = via_win_helper ? "window_moe_layer" : "moe_card";
    for (int il = 0; il < 4; ++il) {{
        bool found = false;
        for (const auto& ev : g_sim.events) {{
            if (ev.kind == target && ev.arg0 == il) {{
                found = true;
                if (ev.flag0 != exp[il]) {{
                    std::fprintf(stderr, "DEFER_MISMATCH %s il=%d got=%d exp=%d\\n",
                                 label, il, int(ev.flag0), int(exp[il]));
                    return false;
                }}
            }}
        }}
        if (!found) {{
            std::fprintf(stderr, "DEFER_LAYER_MISSING %s il=%d\\n", label, il);
            return false;
        }}
    }}
    if (g_allow_defer_moe_combine) {{
        std::fprintf(stderr, "DEFER_LEAKED_TRUE %s\\n", label);
        return false;
    }}
    return true;
}}

static bool verify_post_loop_order(const char* label, const Engine* e, bool expect_draft_hn) {{
    const int s_out = find_ev("output_rows");
    const int s_tail = find_ev("tail_logits");
    int s_flush = -1;
    for (const auto& ev : g_sim.events) {{
        if (ev.kind == "flush_moe_combine" && ev.seq > s_out && (s_tail < 0 || ev.seq < s_tail)) {{
            s_flush = ev.seq;
            break;
        }}
    }}
    const int s_hn = find_hn_d2d(e);
    if (s_out < 0 || s_flush < 0 || s_tail < 0) {{
        std::fprintf(stderr, "ORDER_MISSING %s out=%d flush=%d tail=%d\\n", label, s_out, s_flush, s_tail);
        return false;
    }}
    if (!(s_out < s_flush && s_flush < s_tail)) {{
        std::fprintf(stderr, "ORDER_BROKEN %s out=%d flush=%d tail=%d\\n", label, s_out, s_flush, s_tail);
        return false;
    }}
    if (expect_draft_hn) {{
        if (s_hn < 0 || !(s_flush < s_hn && s_hn < s_tail)) {{
            std::fprintf(stderr, "HN_ORDER_BROKEN %s flush=%d hn=%d tail=%d\\n", label, s_flush, s_hn, s_tail);
            return false;
        }}
    }} else {{
        if (s_hn >= 0) {{
            std::fprintf(stderr, "UNEXPECTED_HN_COPY %s hn=%d\\n", label, s_hn);
            return false;
        }}
    }}
    if (g_sim.tail_last_split_lmhead) {{
        std::fprintf(stderr, "SPLIT_LMHEAD_TRUE_DEADLOCK %s\\n", label);
        return false;
    }}
    if (g_sim.exec_graph_calls != 1) {{
        std::fprintf(stderr, "EXEC_GRAPH_CALLS %s got=%d\\n", label, g_sim.exec_graph_calls);
        return false;
    }}
    if (g_sim.last_allow_graph) {{
        if (g_sim.last_wkey.empty() || ((uint32_t(g_sim.last_wkey[0]) & 0xFFFFFF00u) != 0x53475000u)) {{
            std::fprintf(stderr, "BAD_WKEY_NS %s wkey0=0x%08x\\n",
                         label, g_sim.last_wkey.empty() ? 0u : uint32_t(g_sim.last_wkey[0]));
            return false;
        }}
    }}
    if (g_sim.cur_dev != 7) {{
        std::fprintf(stderr, "PREV_DEV_NOT_RESTORED %s cur_dev=%d\\n", label, g_sim.cur_dev);
        return false;
    }}
    bool saw_target_dev = false;
    for (int d : g_sim.dev_history) if (d == e->device_) saw_target_dev = true;
    if (!saw_target_dev) {{
        std::fprintf(stderr, "TARGET_DEV_NEVER_SET %s dev=%d\\n", label, e->device_);
        return false;
    }}
    return true;
}}

int main() {{
    uint32_t wkey_step3 = 0, wkey_eval = 0, wkey_win = 0;

    // 1. step3 CCT across dev=(0,1) x draft=(F,T) x picks=(F,T) x df2=(F,T) x n=(1,4)
    struct Step3Row {{ int dev; bool draft; bool picks; bool df2; int n; const char* lbl; }};
    const Step3Row s3_rows[] = {{
        {{0, false, false, false, 1, "s3_d0_nodraft_nopicks_nodf2_n1"}},
        {{1, true,  true,  true,  4, "s3_d1_draft_picks_df2_n4"}},
        {{0, true,  false, true,  2, "s3_d0_draft_nopicks_df2_n2"}},
        {{1, false, true,  false, 2, "s3_d1_nodraft_picks_nodf2_n2"}},
    }};
    for (const auto& r : s3_rows) {{
        g_sim.reset(7);
        auto q = make_q4(r.dev, r.df2);
        q->draft_ = r.draft;
        q->step_picks_ = r.picks;
        const int seqs[4] = {{0, 1, 2, 3}};
        const int32_t toks[4] = {{11, 22, 33, 44}};
        const bool ok = musa_single_gpu_step3(q.get(), seqs, toks, r.n);
        if (!ok) {{ std::fprintf(stderr, "S3_FAIL %s\\n", r.lbl); return 1; }}
        if (!verify_defer_map(r.lbl, r.df2, false)) return 1;
        if (!verify_post_loop_order(r.lbl, q.get(), r.draft)) return 1;
        if (g_sim.tail_last_picks != r.picks || g_sim.tail_last_eval_dst != false || g_sim.tail_last_n != r.n) {{
            std::fprintf(stderr, "S3_TAIL_MISMATCH %s\\n", r.lbl); return 1;
        }}
        if (q->picks_ != r.picks || q->step_picks_ != false || q->bound_ != 0) {{
            std::fprintf(stderr, "S3_STATE_MISMATCH %s\\n", r.lbl); return 1;
        }}
        if (r.n == 2 && !r.picks && !r.draft) wkey_step3 = uint32_t(g_sim.last_wkey[0]);
    }}
    // step3 counterexamples: split_, bad seqs (must restore step_picks_ on failure!), null ptrs
    {{
        auto q = make_q4(0, false); q->split_ = true; q->step_picks_ = true;
        int s[1] = {{0}}; int32_t t[1] = {{5}};
        if (musa_single_gpu_step3(q.get(), s, t, 1)) {{ std::fprintf(stderr, "S3_NEG_SPLIT\\n"); return 1; }}
        if (!q->step_picks_) {{ std::fprintf(stderr, "S3_NEG_SPLIT_CLOBBERED_PICKS\\n"); return 1; }}
        q->split_ = false; q->step_picks_ = true;
        int bad_s[1] = {{99}};
        if (musa_single_gpu_step3(q.get(), bad_s, t, 1)) {{ std::fprintf(stderr, "S3_NEG_BADSEQ\\n"); return 1; }}
        if (!q->step_picks_) {{ std::fprintf(stderr, "S3_NEG_BADSEQ_CLOBBERED_PICKS\\n"); return 1; }}
    }}

    // 2. eval CCT: fast_picks, draft+ahead=(F,T), counterexamples
    struct EvalRow {{ int dev; bool draft; bool had_ahead; bool picks; bool fast_elig; bool df2; const char* lbl; }};
    const EvalRow ev_rows[] = {{
        {{0, false, false, false, true,  false, "ev_d0_fastpicks"}},
        {{1, true,  false, true,  false, true,  "ev_d1_draft_noahead_df2"}},
        {{0, true,  true,  false, false, false, "ev_d0_draft_hadahead"}},
        {{1, false, false, false, false, false, "ev_d1_plain_logits"}},
    }};
    for (const auto& r : ev_rows) {{
        g_sim.reset(7);
        sym_fast_picks_clear_window();
        g_fast_picks.eligible = r.fast_elig;
        auto q = make_q4(r.dev, r.df2);
        q->draft_ = r.draft;
        q->eval_picks_ = r.picks;
        const int32_t tok = 77;
        const int64_t pos0 = q->pos_;
        if (r.had_ahead) {{ q->ahead_pos_ = pos0; q->ahead_tok_ = tok; }}
        Engine* e = q.get();
        const int32_t* tokens = &tok;
        const int n = 1;
        const bool want_logits = true;
        const bool ok = {call_eval_expr};
        if (!ok) {{ std::fprintf(stderr, "EV_FAIL %s\\n", r.lbl); return 1; }}
        if (!verify_defer_map(r.lbl, r.df2, false)) return 1;
        if (!verify_post_loop_order(r.lbl, q.get(), r.draft)) return 1;
        const bool exp_eff_picks = r.picks || r.fast_elig;
        if (g_sim.tail_last_picks != exp_eff_picks || g_sim.tail_last_eval_dst != true || g_sim.tail_last_n != 1) {{
            std::fprintf(stderr, "EV_TAIL_MISMATCH %s picks=%d eval_dst=%d\\n",
                         r.lbl, int(g_sim.tail_last_picks), int(g_sim.tail_last_eval_dst));
            return 1;
        }}
        if (r.fast_elig && (g_fast_picks.base_ptr != q->h_logits_ || g_fast_picks.valid_rows != 1 || g_fast_picks.picks_ptr != q->h_picks_)) {{
            std::fprintf(stderr, "EV_FAST_PICKS_MISMATCH %s\\n", r.lbl); return 1;
        }}
        if (find_ev("on_eval_done", int(pos0)) < 0) {{
            std::fprintf(stderr, "EV_ON_EVAL_DONE_MISSING %s\\n", r.lbl); return 1;
        }}
        if (r.draft) {{
            bool saw_dr = false;
            for (const auto& ev : g_sim.events) {{
                if (ev.kind == "draft_rows") {{
                    saw_dr = true;
                    if (ev.arg0 != int(pos0) || ev.arg1 != (r.had_ahead ? 1 : 0)) {{
                        std::fprintf(stderr, "EV_DRAFT_ROWS_MISMATCH %s pos=%d from=%d\\n", r.lbl, ev.arg0, ev.arg1);
                        return 1;
                    }}
                }}
            }}
            if (!saw_dr) {{ std::fprintf(stderr, "EV_DRAFT_ROWS_MISSING %s\\n", r.lbl); return 1; }}
        }}
        if (q->pos_ != pos0 + 1) {{
            std::fprintf(stderr, "EV_POS_NOT_ADVANCED %s pos=%lld exp=%lld\\n",
                         r.lbl, (long long)q->pos_, (long long)(pos0 + 1));
            return 1;
        }}
        if (!r.draft && !r.picks && !r.fast_elig) wkey_eval = uint32_t(g_sim.last_wkey[0]);
    }}
    // eval counterexamples
    {{
        auto q = make_q4(0, false);
        const int32_t toks[2] = {{1, 2}};
        Engine* e = q.get();
        const int32_t* tokens = toks;
        {{ int n = 2; bool want_logits = true; if ({call_eval_expr}) {{ std::fprintf(stderr, "EV_NEG_N2\\n"); return 1; }} }}
        {{ int n = 1; bool want_logits = false; if ({call_eval_expr}) {{ std::fprintf(stderr, "EV_NEG_NOLOGITS\\n"); return 1; }} }}
        q->m_image_pos = q->pos_;
        {{ int n = 1; bool want_logits = true; if ({call_eval_expr}) {{ std::fprintf(stderr, "EV_NEG_IMAGE\\n"); return 1; }} }}
        q->m_image_pos = -1;
        q->draft_ = true; g_sim.sym_pp_draft_on = false;
        {{ int n = 1; bool want_logits = true; if ({call_eval_expr}) {{ std::fprintf(stderr, "EV_NEG_DRAFT_OFF\\n"); return 1; }} }}
        g_sim.sym_pp_draft_on = true;
    }}

    // 3. window(t) CCT: t=2 (un-chunked) & t=6 (chunked > card_rows=32), draft=(F,T), fast_picks, counterexamples
    struct WinRow {{ int dev; int t; bool draft; bool picks; bool fast_elig; bool df2; const char* lbl; }};
    const WinRow win_rows[] = {{
        {{0, 2, false, false, true,  false, "win_d0_t2_fastpicks"}},
        {{1, 6, true,  true,  false, true,  "win_d1_t6_chunked_draft_df2"}},
        {{0, 4, true,  false, true,  false, "win_d0_t4_draft_fastpicks"}},
    }};
    for (const auto& r : win_rows) {{
        g_sim.reset(7);
        sym_fast_picks_clear_window();
        g_fast_picks.eligible = r.fast_elig;
        auto q = make_q4(r.dev, r.df2);
        q->draft_ = r.draft;
        q->eval_picks_ = r.picks;
        q->m_card_rows = 32;  // t=6 * n_used=8 = 48 > 32 -> forces chunked sym_pp_window_moe_layer!
        const int32_t toks[8] = {{10, 11, 12, 13, 14, 15, 16, 17}};
        const bool ok = musa_single_gpu_window(q.get(), toks, r.t);
        if (!ok) {{ std::fprintf(stderr, "WIN_FAIL %s\\n", r.lbl); return 1; }}
        if (!verify_defer_map(r.lbl, r.df2, true)) return 1;
        if (!verify_post_loop_order(r.lbl, q.get(), r.draft)) return 1;
        const bool exp_fast = !r.picks && r.fast_elig && r.t <= 4;
        const bool exp_eff = r.picks || exp_fast;
        if (g_sim.tail_last_picks != exp_eff || g_sim.tail_last_eval_dst != false || g_sim.tail_last_n != r.t) {{
            std::fprintf(stderr, "WIN_TAIL_MISMATCH %s\\n", r.lbl); return 1;
        }}
        if (q->win_ != r.t || q->windowed_ != false || q->snap_bits_ != 0) {{
            std::fprintf(stderr, "WIN_STATE_MISMATCH %s\\n", r.lbl); return 1;
        }}
        for (int i = 0; i < r.t; ++i) {{
            if (q->win_tok_[i] != toks[i]) {{ std::fprintf(stderr, "WIN_TOK_MISMATCH %s\\n", r.lbl); return 1; }}
        }}
        if (exp_fast && (g_fast_picks.base_ptr != q->h_wlogits_ || g_fast_picks.valid_rows != r.t)) {{
            std::fprintf(stderr, "WIN_FAST_PICKS_MISMATCH %s\\n", r.lbl); return 1;
        }}
        if (r.t == 2) wkey_win = uint32_t(g_sim.last_wkey[0]);
    }}
    // wkey distinctness between step3 and window (avoid graph cache collision for n==t==2!)
    if (wkey_step3 != 0 && wkey_win != 0 && wkey_step3 == wkey_win) {{
        std::fprintf(stderr, "WKEY_STEP3_WIN_COLLISION 0x%08x\\n", wkey_step3);
        return 1;
    }}
    // window counterexamples (t<2, t>8, >opt.window, >wlogits_rows, >max_context, fuse_draft, image at last tok, missing snap)
    {{
        const int32_t toks[10] = {{1,2,3,4,5,6,7,8,9,10}};
        auto check_wneg = [&](const char* lbl, auto mutate_fn, int t) -> bool {{
            g_sim.reset(7);
            auto q = make_q4(0, false);
            mutate_fn(*q);
            if (musa_single_gpu_window(q.get(), toks, t)) {{
                std::fprintf(stderr, "WIN_NEG_ACCEPTED %s\\n", lbl);
                return false;
            }}
            return true;
        }};
        if (!check_wneg("t1", [](Qwen4&) {{}}, 1)) return 1;
        if (!check_wneg("t9", [](Qwen4& q) {{ q.opt_.window = 16; q.wlogits_rows_ = 16; }}, 9)) return 1;
        if (!check_wneg("t_gt_opt_win", [](Qwen4& q) {{ q.opt_.window = 3; }}, 4)) return 1;
        if (!check_wneg("t_gt_wlogits", [](Qwen4& q) {{ q.wlogits_rows_ = 3; }}, 4)) return 1;
        if (!check_wneg("ctx_overflow", [](Qwen4& q) {{ q.pos_ = q.opt_.max_context - 2; }}, 3)) return 1;
        if (!check_wneg("fuse_draft", [](Qwen4& q) {{ q.fuse_draft_ = true; }}, 2)) return 1;
        if (!check_wneg("image_last_tok", [](Qwen4& q) {{ q.m_image_pos = q.pos_ + 3; }}, 4)) return 1;
        if (!check_wneg("null_snap", [](Qwen4& q) {{ q.rec_n_ = 16; q.snap_ = nullptr; }}, 2)) return 1;
        if (!check_wneg("zero_snap_places", [](Qwen4& q) {{ q.rec_n_ = 16; q.snap_places_ = 0; }}, 2)) return 1;
        if (!check_wneg("small_card_rows", [](Qwen4& q) {{ q.m_card_rows = 4; }}, 2)) return 1;
    }}

    std::printf("R3_EXEC_ALL_OK\\n");
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def _build_r4_reserve_exe(self, src_clean: str, tag: str) -> Path:
        bpw_fn = extract_function(src_clean, "musa_gguf_type_bpw_le_3p5")
        auto_fn = extract_function(src_clean, "musa_u3_experts_auto_enabled")
        fast_fn = extract_function(src_clean, "musa_single_gpu_fastpath_enabled")
        plan_sec = extract_fill_reserve_section(src_clean)
        if not (bpw_fn and auto_fn and fast_fn and plan_sec):
            raise AssertionError(
                f"R4 extraction failed: bpw={bool(bpw_fn)} auto={bool(auto_fn)} "
                f"fast={bool(fast_fn)} plan={bool(plan_sec)}"
            )

        code = f"""
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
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
inline bool native_mmvq_supported(int) {{ return true; }}
}}  // namespace strata::kernels

namespace gm {{
inline bool imma_u3_eligible_shape(int n_in, int n_out) {{ return (n_in % 256 == 0) && (n_out % 32 == 0); }}
inline size_t imma_u4_align256(size_t b) {{ return (b + 255u) & ~size_t(255u); }}
inline size_t imma_u3_bytes(int n_in, int n_out) {{
    const size_t blocks = size_t(n_out) * size_t(n_in / 256);
    return blocks * 100u;  // 96B code + 4B meta per 256 weights = 3.125 bpw
}}
}}  // namespace gm

using strata::poly::type_block_bytes;
using strata::poly::type_block_values;

{bpw_fn}

{auto_fn}

{fast_fn}

struct Layer {{
    bool moe = true;
    uint32_t gu_type = 0;
    uint32_t u_type = 0;
    uint32_t d_type = 0;
    size_t gu2() const {{ return 600000u; }}
    size_t d_bytes = 300000u;
}};

struct FakeOpt {{
    int vram_reserve_mib = -1;
    int batch = 0;
}};

struct FakeEngine {{
    int device_ = 0;
    int n_layer_ = 40;
    bool split_ = false;
    std::unique_ptr<FakeEngine> next_;
    int reserve_mib_ = -1;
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

int main(int argc, char** argv) {{
    if (argc < 7) return 2;
    const int is_split = std::atoi(argv[1]);
    const int has_next = std::atoi(argv[2]);
    const int cli_res = std::atoi(argv[3]);
    const int batch = std::atoi(argv[4]);
    const size_t free_mib = size_t(std::atoll(argv[5]));
    const int n_layers = std::atoi(argv[6]);

    using T = strata::quant::Type;
    FakeEngine eng;
    eng.n_layer_ = 40;
    eng.split_ = (is_split != 0);
    if (has_next != 0) eng.next_ = std::make_unique<FakeEngine>();
    eng.opt_.vram_reserve_mib = cli_res;
    eng.opt_.batch = batch;
    eng.layers_.resize(size_t(n_layers));
    for (int i = 0; i < n_layers; ++i) {{
        eng.layers_[size_t(i)].moe = true;
        eng.layers_[size_t(i)].gu_type = uint32_t(T::IQ2_S);
        eng.layers_[size_t(i)].u_type = uint32_t(T::IQ2_S);
        eng.layers_[size_t(i)].d_type = uint32_t(T::IQ3_S);
    }}

    FakeEngine* e = &eng;
    g_mock_free_b = free_mib << 20;
    g_fallback_called = false;
    const int n_embd = 2048;
    const int n_ff = 512;
    const int n_exp = 256;
    const int moe_layers = int(e->layers_.size());
    const size_t kTail = 256u;
    const size_t u4_slot_bytes = 1597696u;
    const size_t own_scratch_bytes = 16u << 20;
    uint64_t layer_mask = 0;

    int out_u3 = -1, out_u4 = -1, out_nat = -1;
    auto run_plan = [&]() {{
        {plan_sec}
        out_u3 = u3_layers;
        out_u4 = u4_layers;
        out_nat = native_layers;
    }};
    run_plan();
    std::printf("fb=%d res=%d u3=%d u4=%d nat=%d\\n",
                g_fallback_called ? 1 : 0, eng.reserve_mib_, out_u3, out_u4, out_nat);
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(
            self.tmp_dir, tag, code,
            extra_srcs=[QUANT_TYPES_CPP],
            extra_includes=[QUANT_INCLUDE, QUANT_SRC_DIR],
        )

    def _run_r4_reserve_cct(self, exe: Path) -> List[str]:
        errs: List[str] = []
        # 40L U3 @ 256 exp * 1,229,056 B = 12,585,533,440 B ~= 12,002.5 MiB; + own_scratch 16 MiB ~= 12,018.5 MiB.
        # With default_res=2400: need budget >= 12,003 -> requires free >= 14,419 MiB.
        # At free=12,700 MiB:
        #   res=2400 -> budget=10,283 < 12,002 (triggers trim/fallback if not widened!)
        #   res=512  -> budget=12,171 >= 12,002 (fits all 40L U3 with 0 native!)
        #   res=640  -> budget=12,043 >= 12,002 (fits all 40L U3 with 0 native!)
        # At free=12,580 MiB (the razor edge between 512 and 640 floor!):
        #   res=512  -> budget=12,051 >= 12,002 (batch<4 fits all 40L U3 at res=512, nat=0!)
        #   res=640  -> budget=11,923 <  12,002 (batch>=4 MUST NOT dip below 640 MiB floor!)
        # Row: (lbl, env_u3, env_fast, env_res, split, next, cli_res, batch, free_mib, n_layers, check_fn)
        rows = [
            # Single-GPU U3 widening: batch < 4 -> floor 512, 0 native, stderr diagnostic
            ("sgp_u3_b0_widen_512", "1", None, None, 0, 0, -1, 0, 12700, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 512 and d["u3"] == 40 and d["nat"] == 0 and len(err.strip()) > 0),
            ("sgp_u3_b3_razor_512", "1", None, None, 0, 0, -1, 3, 12580, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 512 and d["u3"] == 40 and d["nat"] == 0),
            # Single-GPU U3 widening: batch >= 4 -> floor 640 (never 512!)
            ("sgp_u3_b4_widen_640", "1", None, None, 0, 0, -1, 4, 12700, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 640 and d["u3"] == 40 and d["nat"] == 0 and len(err.strip()) > 0),
            ("sgp_u3_b8_widen_640", "1", None, None, 0, 0, -1, 8, 12700, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 640 and d["u3"] == 40 and d["nat"] == 0),
            ("sgp_u3_b4_razor_floor640", "1", None, None, 0, 0, -1, 4, 12580, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] >= 640 and d["nat"] >= 1)),
            # Single-GPU auto mode (UD-IQ2_M) also widens because u3_layers == 40 > 0
            ("sgp_auto_iq2_b1_widen_512", "auto", None, None, 0, 0, -1, 1, 12700, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 512 and d["u3"] == 40 and d["nat"] == 0),
            # Plenty of VRAM (free=16000 -> budget=13583 >= 12002): keep default 2400 untouched
            ("sgp_u3_plenty_keep_2400", "1", None, None, 0, 0, -1, 2, 16000, 40,
             lambda d, err: d["fb"] == 0 and d["res"] == 2400 and d["u3"] == 40 and d["nat"] == 0),
            # Guard 1: explicit env HERD_MUSA_U4_RESERVE_MIB=2400 MUST NEVER be lowered
            ("neg_explicit_env_2400", "1", None, "2400", 0, 0, -1, 2, 12700, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["nat"] > 0)),
            # Guard 2: explicit CLI --vram-reserve-mib 2400 MUST NEVER be lowered
            ("neg_explicit_cli_2400", "1", None, None, 0, 0, 2400, 2, 12700, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["nat"] > 0)),
            # Guard 3: dual-card split_=true MUST NEVER lower reserve
            ("neg_dual_split_true", "1", None, None, 1, 0, -1, 2, 12700, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["nat"] > 0)),
            # Guard 4: chained next_!=nullptr MUST NEVER lower reserve
            ("neg_next_nonnull", "1", None, None, 0, 1, -1, 2, 12700, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["nat"] > 0)),
            # Guard 5: pure U4 (u3_layers == 0) MUST NEVER lower reserve (40L U4 ~= 15,237 MiB)
            ("neg_pure_u4_no_widen", "0", None, None, 0, 0, -1, 2, 16000, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["u3"] == 0 and d["nat"] > 0)),
            # Guard 6: HERD_MUSA_SINGLE_GPU_FAST=0 MUST NEVER lower reserve
            ("neg_fast_disabled", "1", "0", None, 0, 0, -1, 2, 12700, 40,
             lambda d, err: d["fb"] == 1 or (d["res"] == 2400 and d["nat"] > 0)),
        ]
        for lbl, eu3, efast, eres, sp, nx, cli_r, bat, fmib, nl, pred in rows:
            env = os.environ.copy()
            for k in (ENV_U3, ENV_FAST, ENV_RES):
                env.pop(k, None)
            if eu3 is not None:
                env[ENV_U3] = eu3
            if efast is not None:
                env[ENV_FAST] = efast
            if eres is not None:
                env[ENV_RES] = eres
            res = subprocess.run(
                [str(exe), str(sp), str(nx), str(cli_r), str(bat), str(fmib), str(nl)],
                env=env, capture_output=True, text=True,
            )
            if res.returncode != 0:
                errs.append(f"R4[{lbl}] rc={res.returncode} err={res.stderr!r}")
                continue
            kv = dict(tok.split("=") for tok in res.stdout.strip().split() if "=" in tok)
            parsed = {k: int(v) for k, v in kv.items()}
            if not pred(parsed, res.stderr):
                errs.append(f"R4[{lbl}] FAILED parsed={parsed} stderr={res.stderr!r}")
        return errs

    def _build_r5_load_exe(self, src_clean: str, tag: str) -> Path:
        fn_fast = extract_function(src_clean, "musa_single_gpu_fastpath_enabled")
        fn_trim = extract_function(src_clean, "musa_single_gpu_trim_prompt_enabled")
        fn_load = extract_function(src_clean, "musa_engine_load", ret_pat=r"(?:static\s+|inline\s+)*void")
        if not (fn_fast and fn_trim and fn_load):
            raise AssertionError(
                f"R5 extraction failed: fast={bool(fn_fast)} trim={bool(fn_trim)} load={bool(fn_load)}"
            )

        # Pull any additional local helper referenced by `musa_engine_load` (e.g., u3 env checker)
        extra_fns: List[str] = []
        seen = {"musa_single_gpu_fastpath_enabled", "musa_single_gpu_trim_prompt_enabled",
                "musa_engine_load", "original_engine_load", "cudaGetDevice", "cudaSetDevice",
                "cudaMemGetInfo", "cudaGetLastError"}
        for m in re.finditer(r"\b(musa_\w+)\s*\(", fn_load):
            cal = m.group(1)
            if cal in seen:
                continue
            seen.add(cal)
            c = extract_function(src_clean, cal)
            if c:
                extra_fns.append(c)

        code = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorUnknown = 1;

static int g_cur_dev = 0;
static size_t g_total_b = size_t(16) << 30;
static bool g_meminfo_ok = true;
static bool g_tp2_env = false;
static int g_sym_tp2_open_draft_req = -1;

static cudaError_t cudaGetDevice(int* d) {{ if (d) *d = g_cur_dev; return cudaSuccess; }}
static cudaError_t cudaSetDevice(int d) {{ g_cur_dev = d; return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {{
    if (!g_meminfo_ok) return cudaErrorUnknown;
    if (f) *f = g_total_b / 2u;
    if (t) *t = g_total_b;
    return cudaSuccess;
}}

namespace gm {{
struct SymTp2EngineInfo {{ void* engine = nullptr; void* stream = nullptr; int rank = 0; }};
inline bool sym_tp2_enabled_by_env() noexcept {{ return g_tp2_env; }}
inline bool sym_tp2_init_runtime() noexcept {{ return true; }}
inline bool sym_tp2_register_engine(const SymTp2EngineInfo&) noexcept {{ return true; }}
inline void sym_tp2_unregister_engine(void*) noexcept {{}}
inline void sym_tp2_update_engine_stream(void*, void*) noexcept {{}}
}}  // namespace gm

struct Options {{
    int stage_mib = 0;
    int prompt_batch = 512;
    bool draft = true;
    int batch = 4;
    std::string draft_model;
}};

struct Engine {{
    virtual ~Engine() = default;
    bool split_ = false;
    std::unique_ptr<Engine> next_;
    int device_ = 0;
    int lo_ = 0;
    int end_ = -1;
    void* st_ = nullptr;
}};
struct Qwen4 : Engine {{}};

static Options g_seen_opt{{}};
static int g_orig_load_calls = 0;
static void original_engine_load(Engine*, const Options& o) {{
    ++g_orig_load_calls;
    g_seen_opt = o;
}}

{fn_fast}

{fn_trim}

{chr(10).join(extra_fns)}

{fn_load}

int main(int argc, char** argv) {{
    if (argc < 11) return 2;
    const int is_split = std::atoi(argv[1]);
    const int has_next = std::atoi(argv[2]);
    const int is_q4 = std::atoi(argv[3]);
    const int mem_ok = std::atoi(argv[4]);
    const uint64_t total_bytes = std::strtoull(argv[5], nullptr, 10);
    const int stage_mib = std::atoi(argv[6]);
    const int prompt_batch = std::atoi(argv[7]);
    const int draft = std::atoi(argv[8]);
    const int batch = std::atoi(argv[9]);
    const int tp2_on = std::atoi(argv[10]);

    g_cur_dev = 0;
    g_meminfo_ok = (mem_ok != 0);
    g_total_b = size_t(total_bytes);
    g_tp2_env = (tp2_on != 0);
    g_orig_load_calls = 0;

    std::unique_ptr<Engine> e = is_q4 ? std::unique_ptr<Engine>(std::make_unique<Qwen4>())
                                      : std::make_unique<Engine>();
    e->split_ = (is_split != 0);
    if (has_next != 0) e->next_ = std::make_unique<Qwen4>();

    Options o;
    o.stage_mib = stage_mib;
    o.prompt_batch = prompt_batch;
    o.draft = (draft != 0);
    o.batch = batch;

    musa_engine_load(e.get(), o);
    // Caller's const Options `o` must never be mutated, and original_engine_load must run exactly once
    if (g_orig_load_calls != 1) {{
        std::fprintf(stderr, "ORIG_LOAD_CALLS=%d\\n", g_orig_load_calls);
        return 1;
    }}
    std::printf("stage=%d pb=%d\\n", g_seen_opt.stage_mib, g_seen_opt.prompt_batch);
    return 0;
}}
"""
        assert self.tmp_dir is not None
        return compile_cpp(self.tmp_dir, tag, code)

    def _run_r5_load_cct(self, exe: Path) -> List[str]:
        errs: List[str] = []
        GIB = 1 << 30
        # Algorithm G 10-axis CCT matrix: (lbl, u3, fast, trim, split, next, q4, mem_ok, tot_b, stage, pb, draft, batch, tp2, exp_stage, exp_pb)
        rows = [
            # All 5 U3 env spellings on 16 GiB single-GPU Qwen4 trim both stage_mib=0->1 and pb=512->256
            ("u3_1_16g_trim_both",    "1",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  1, 256),
            ("u3_main_16g_trim_both", "main", None, None, 0, 0, 1, 1, 16 * GIB,     0, 1024, 1, 2, 0,  1, 256),
            ("u3_MAIN_16g_trim_both", "MAIN", None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 1, 0,  1, 256),
            ("u3_auto_16g_trim_both", "auto", None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  1, 256),
            ("u3_AUTO_18g_exact",     "AUTO", None, None, 0, 0, 1, 1, 18 * GIB,     0,  512, 1, 4, 0,  1, 256),
            # Non-zero explicit stage_mib MUST NEVER be clobbered, while pb still trims
            ("explicit_stage64_kept", "1",    None, None, 0, 0, 1, 1, 16 * GIB,    64,  512, 1, 4, 0, 64, 256),
            # TRIM_PROMPT=0 keeps prompt_batch=512, while stage_mib=0 STILL slims to 1!
            ("trim_off_stage_still1", "1",    None, "0",  0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  1, 512),
            # draft=false or batch=0 or pb<=256: stage_mib=0->1, prompt_batch preserved verbatim
            ("nodraft_keeps_pb512",   "1",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 0, 4, 0,  1, 512),
            ("batch0_keeps_pb512",    "1",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 0, 0,  1, 512),
            ("pb128_not_enlarged",    "1",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  128, 1, 4, 0,  1, 128),
            ("pb256_exact_kept",      "1",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  256, 1, 4, 0,  1, 256),
            # Negative gates: MUST leave BOTH stage_mib=0 and prompt_batch=512 completely untouched!
            ("neg_u3_unset",          None,   None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_u3_empty",          "",     None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_u3_zero",           "0",    None, None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_fast_off",          "1",    "0",  None, 0, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_split_dual",        "1",    None, None, 1, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_next_nonnull",      "1",    None, None, 0, 1, 1, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_non_qwen4",         "1",    None, None, 0, 0, 0, 1, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_24g_card",          "1",    None, None, 0, 0, 1, 1, 24 * GIB,     0,  512, 1, 4, 0,  0, 512),
            ("neg_18g_plus_1b",       "1",    None, None, 0, 0, 1, 1, 18 * GIB + 1, 0,  512, 1, 4, 0,  0, 512),
            ("neg_total_0",           "1",    None, None, 0, 0, 1, 1, 0,            0,  512, 1, 4, 0,  0, 512),
            ("neg_meminfo_fail",      "1",    None, None, 0, 0, 1, 0, 16 * GIB,     0,  512, 1, 4, 0,  0, 512),
            # Dual-GPU sym_tp2 Chesterton's fence untouched
            ("tp2_dual_preserved",    "1",    None, None, 1, 0, 1, 1, 16 * GIB,     0,  512, 1, 4, 1,  0, 512),
        ]
        for (lbl, eu3, efast, etrim, sp, nx, q4, mok, tb, smib, pb, dr, bat, tp2, exp_s, exp_pb) in rows:
            env = os.environ.copy()
            for k in (ENV_U3, ENV_FAST, ENV_TRIM):
                env.pop(k, None)
            if eu3 is not None:
                env[ENV_U3] = eu3
            if efast is not None:
                env[ENV_FAST] = efast
            if etrim is not None:
                env[ENV_TRIM] = etrim
            res = subprocess.run(
                [str(exe), str(sp), str(nx), str(q4), str(mok), str(tb),
                 str(smib), str(pb), str(dr), str(bat), str(tp2)],
                env=env, capture_output=True, text=True,
            )
            if res.returncode != 0:
                errs.append(f"R5[{lbl}] rc={res.returncode} err={res.stderr!r}")
                continue
            kv = dict(tok.split("=") for tok in res.stdout.strip().split() if "=" in tok)
            got_s, got_pb = int(kv["stage"]), int(kv["pb"])
            if got_s != exp_s or got_pb != exp_pb:
                errs.append(f"R5[{lbl}] got=(stage={got_s},pb={got_pb}) exp=(stage={exp_s},pb={exp_pb})")
        return errs

    # -------------------------------------------------------------------------
    # Tests Mapped to Ordered Requirement Subsets of 2^6
    # -------------------------------------------------------------------------

    def test_r0_static_contract_and_chesterton_fences(self) -> None:
        """{R1, R2, R3, R4, R5}: static structural contract + dual-GPU & l3b fences."""
        errs = audit_static_contract(self.seams_raw)
        self.assertEqual(errs, [], "Static contract violations:\n  " + "\n  ".join(errs))

    def test_r1_fail_closed_env_switches_cct(self) -> None:
        """{R1}: live-compiled UBSan subprocess CCT for FAST & TRIM_PROMPT env parsers."""
        exe = self._build_r1_r2_exe(self.seams_clean, "live_r1_r2")
        errs = self._run_env_table(exe, "env_fast", ENV_FAST, ENV_TRIM)
        errs += self._run_env_table(exe, "env_trim", ENV_TRIM, ENV_FAST)
        self.assertEqual(errs, [], "R1 env failures:\n  " + "\n  ".join(errs))

    def test_r2_single_gpu_can_take_cct(self) -> None:
        """{R1, R2}: live-compiled UBSan CCT for all 14 `musa_single_gpu_can_take` preconditions."""
        exe = self._build_r1_r2_exe(self.seams_clean, "live_r2_can")
        for fast_val in (None, "1", "0"):
            env = os.environ.copy()
            env.pop(ENV_FAST, None)
            if fast_val is not None:
                env[ENV_FAST] = fast_val
            res = subprocess.run([str(exe), "can_take"], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"FAST={fast_val!r} failed: {res.stderr}")
            self.assertIn("CAN_TAKE_ALL_OK", res.stdout)

    def test_r3_whole_pass_exec_causality_and_guards(self) -> None:
        """{R1, R2, R3}: live UBSan causality sim for step3/eval/window defer, flush<hn<tail, wkey & guards."""
        exe = self._build_r3_exec_exe(self.seams_clean, "live_r3_exec")
        env = os.environ.copy()
        env.pop(ENV_FAST, None)
        res = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"R3 exec failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
        self.assertIn("R3_EXEC_ALL_OK", res.stdout)

    def test_r4_fill_expert_cache_single_gpu_u3_reserve_cct(self) -> None:
        """{R1, R4}: live UBSan CCT for single-GPU U3 adaptive reserve floor (512/640) & non-override guards."""
        exe = self._build_r4_reserve_exe(self.seams_clean, "live_r4_res")
        errs = self._run_r4_reserve_cct(exe)
        self.assertEqual(errs, [], "R4 reserve failures:\n  " + "\n  ".join(errs))

    def test_r5_engine_load_single_gpu_u3_slimming_cct(self) -> None:
        """{R1, R5}: live UBSan CCT for `musa_engine_load` stage_mib/prompt_batch slimming across 23 rows."""
        exe = self._build_r5_load_exe(self.seams_clean, "live_r5_load")
        errs = self._run_r5_load_cct(exe)
        self.assertEqual(errs, [], "R5 engine_load failures:\n  " + "\n  ".join(errs))

    def test_r6a_static_single_fault_mutation_kill_matrix(self) -> None:
        """{R1..R6}: 6 single-fault static mutants MUST each be killed by exact rule ID."""
        baseline = audit_static_contract(self.seams_raw)
        self.assertEqual(baseline, [], f"Baseline must be clean before static mutations: {baseline}")

        def mutate_in_fn(src: str, fn_name: str, old: str, new: str, ret_pat: str = r"(?:static\s+|inline\s+)*(?:bool|void)") -> str:
            fn = extract_function(src, fn_name, ret_pat=ret_pat)
            self.assertIsNotNone(fn, f"Cannot find `{fn_name}` for static mutation")
            assert fn is not None
            self.assertIn(old, fn, f"Mutation anchor {old!r} missing in `{fn_name}`")
            return src.replace(fn, fn.replace(old, new, 1), 1)

        def mutate_regex_in_sgp(src: str, pat: str, repl: str) -> str:
            sgp_fns = extract_all_matching_functions(src, r"musa_single_gpu_\w+")
            for _, fn in sgp_fns:
                if re.search(pat, fn):
                    mutated_fn, n = re.subn(pat, repl, fn, count=1)
                    if n > 0:
                        return src.replace(fn, mutated_fn, 1)
            self.fail(f"No single-GPU function matched mutation pattern {pat!r}")
            return src

        mutants: List[Tuple[str, Callable[[str], str], str]] = [
            (
                "SM01_BREAK_DEFAULT_RES_2400",
                lambda s: mutate_in_fn(s, "musa_fill_expert_cache", "int default_res = 2400;", "int default_res = 512;", r"(?:static\s+|inline\s+)*void"),
                "R4_DEFAULT_RES_2400_LOCK",
            ),
            (
                "SM02_SGP_WKEY_COLLISION",
                lambda s: mutate_regex_in_sgp(s, r"0x534750[0-9A-Fa-f]{2}\b", "0x53594D10"),
                "R3_SGP_WKEY_COLLISION",
            ),
            (
                "SM03_SPLIT_LMHEAD_TRUE",
                lambda s: mutate_regex_in_sgp(
                    s,
                    r"(sym_pp_gpu1_tail_logits\s*\([^;]*?,\s*)false(\s*\))",
                    r"\g<1>true\g<2>",
                ),
                "R3_SPLIT_LMHEAD_MUST_BE_FALSE",
            ),
            (
                "SM04_BYPASS_EXEC_GRAPH",
                lambda s: mutate_regex_in_sgp(s, r"sym_pp_exec_graph\s*\(", "raw_step_passes_bypass("),
                "R3_USE_LRU_GRAPH",
            ),
            (
                "SM05_BREAK_DUAL_GUARD_STEP3",
                lambda s: mutate_in_fn(s, "musa_sym_pp_step3", "sym_pp_can_take_pair", "disabled_pair_guard", r"(?:static\s+|inline\s+)*void"),
                "R3_DUAL_GUARD_BROKEN",
            ),
            (
                "SM06_DROP_WINDOW_MOE_HELPER",
                lambda s: mutate_regex_in_sgp(s, r"sym_pp_window_moe_layer\s*\(", "inline_direct_moe("),
                "R3_WINDOW_MOE_LAYER_REUSE",
            ),
        ]

        for mname, mfn, expected_rule in mutants:
            with self.subTest(mutant=mname):
                mutated = mfn(self.seams_clean)
                self.assertNotEqual(mutated, self.seams_clean, f"{mname} did not change source")
                m_errs = audit_static_contract(mutated)
                self.assertTrue(
                    any(e.startswith(expected_rule + ":") for e in m_errs),
                    f"{mname} NOT killed by {expected_rule}! Got errs={m_errs}",
                )

    def test_r6b_dynamic_compiled_single_fault_mutation_kill_matrix(self) -> None:
        """{R1..R6}: 12 live-compiled UBSan single-fault dynamic mutants MUST be 100% killed."""
        clean = self.seams_clean

        def replace_in_fn(src: str, fn_name: str, pat: str, repl: str,
                          ret_pat: str = r"(?:static\s+|inline\s+|constexpr\s+)*(?:bool|void)") -> str:
            fn = extract_function(src, fn_name, ret_pat=ret_pat)
            self.assertIsNotNone(fn, f"Missing `{fn_name}` for dynamic mutation")
            assert fn is not None
            new_fn, n = re.subn(pat, repl, fn, count=1, flags=re.S)
            self.assertGreater(n, 0, f"Pattern {pat!r} did not match in `{fn_name}`")
            return src.replace(fn, new_fn, 1)

        def replace_in_sgp_exec(src: str, pat: str, repl: str) -> str:
            sgp_fns = extract_all_matching_functions(src, r"musa_single_gpu_\w+")
            out = src
            hits = 0
            for name, fn in sgp_fns:
                if name in ("musa_single_gpu_fastpath_enabled", "musa_single_gpu_trim_prompt_enabled", "musa_single_gpu_can_take"):
                    continue
                new_fn, n = re.subn(pat, repl, fn, flags=re.S)
                if n > 0:
                    out = out.replace(fn, new_fn, 1)
                    hits += n
            self.assertGreater(hits, 0, f"Pattern {pat!r} did not match in any single-GPU executor")
            return out

        # (name, harness_kind, mutator)
        mutants: List[Tuple[str, str, Callable[[str], str]]] = [
            (
                "DM01_ENV_FAST_FAIL_OPEN",
                "r1_fast",
                lambda s: replace_in_fn(s, "musa_single_gpu_fastpath_enabled", r"std::abort\s*\(\s*\)\s*;", "return true;"),
            ),
            (
                "DM02_ENV_TRIM_PREFIX_BUG",
                "r1_trim",
                lambda s: replace_in_fn(
                    s, "musa_single_gpu_trim_prompt_enabled",
                    r"v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'",
                    "v[0] == '0'",
                ),
            ),
            (
                "DM03_CAN_TAKE_ALLOWS_SPLIT",
                "r2_can",
                lambda s: replace_in_fn(s, "musa_single_gpu_can_take", r"!\s*e->split_|e->split_", "false /*split_removed*/"),
            ),
            (
                "DM04_CAN_TAKE_ALLOWS_N33",
                "r2_can",
                lambda s: replace_in_fn(s, "musa_single_gpu_can_take", r"\b32\b", "64"),
            ),
            (
                "DM05_FLUSH_AFTER_HN_COPY",
                "r3_exec",
                lambda s: replace_in_sgp_exec(
                    s,
                    r"flush_pending_moe_combine\s*\(\s*\)\s*;\s*(if\s*\([^{]*draft_[^{]*\{[^{}]*\})",
                    r"\1 flush_pending_moe_combine();",
                ),
            ),
            (
                "DM06_DEFER_IGNORES_HAS_PLE",
                "r3_exec",
                lambda s: replace_in_sgp_exec(s, r"!\s*\w+->blocks_\[[^\]]+\]\.has_ple", "true"),
            ),
            (
                "DM07_DEFER_IGNORES_DF2_TAP",
                "r3_exec",
                lambda s: replace_in_sgp_exec(s, r"!\s*is_df2_tap\b", "true"),
            ),
            (
                "DM08_RESERVE_CLOBBERS_CLI",
                "r4_res",
                lambda s: replace_in_fn(
                    s, "musa_fill_expert_cache",
                    r"!\s*has_cli\b(?=[^;]*musa_single_gpu_fastpath_enabled|[^;]*512)",
                    "true",
                    r"(?:static\s+|inline\s+)*void",
                ),
            ),
            (
                "DM09_RESERVE_DROPS_DUAL_CARD",
                "r4_res",
                lambda s: replace_in_fn(
                    s, "musa_fill_expert_cache",
                    r"!\s*e->split_(?=[^;]*musa_single_gpu_fastpath_enabled|[^;]*512)",
                    "true",
                    r"(?:static\s+|inline\s+)*void",
                ),
            ),
            (
                "DM10_LOAD_CLOBBERS_EXPLICIT_STAGE",
                "r5_load",
                lambda s: replace_in_fn(
                    s, "musa_engine_load",
                    r"\b(?:so|o)\.stage_mib\s*==\s*0\b",
                    "true",
                    r"(?:static\s+|inline\s+)*void",
                ),
            ),
            (
                "DM11_LOAD_TRIMS_WITHOUT_U3",
                "r5_load",
                lambda s: s,  # overridden cleanly below
            ),
            (
                "DM12_LOAD_TRIMS_24G_CARD",
                "r5_load",
                lambda s: replace_in_fn(
                    s, "musa_engine_load",
                    r"\b18\b",
                    "32",
                    r"(?:static\s+|inline\s+)*void",
                ),
            ),
        ]

        # Clean DM11 mutator: disable the U3-active condition directly inside musa_engine_load
        def mut_dm11_no_u3(s: str) -> str:
            fn = extract_function(s, "musa_engine_load", r"(?:static\s+|inline\s+)*void")
            self.assertIsNotNone(fn)
            assert fn is not None
            for pat in (
                r"musa_\w*u3\w*\s*\(\s*\)",
                r"\bu3_(?:req|on|active|enabled|experts\w*)\b",
            ):
                m_matches = list(re.finditer(pat, fn))
                if m_matches:
                    m = m_matches[-1]
                    new_fn = fn[: m.start()] + "true" + fn[m.end() :]
                    return s.replace(fn, new_fn, 1)
            self.fail("DM11 could not locate U3-active guard in musa_engine_load")
            return s

        mutants = [(n, k, mut_dm11_no_u3 if n == "DM11_LOAD_TRIMS_WITHOUT_U3" else f) for (n, k, f) in mutants]

        for mname, kind, mfn in mutants:
            with self.subTest(mutant=mname):
                mutated = mfn(clean)
                self.assertNotEqual(mutated, clean, f"{mname} produced identical source")
                killed = False
                if kind == "r1_fast":
                    exe = self._build_r1_r2_exe(mutated, f"mut_{mname}")
                    killed = len(self._run_env_table(exe, "env_fast", ENV_FAST, ENV_TRIM)) > 0
                elif kind == "r1_trim":
                    exe = self._build_r1_r2_exe(mutated, f"mut_{mname}")
                    killed = len(self._run_env_table(exe, "env_trim", ENV_TRIM, ENV_FAST)) > 0
                elif kind == "r2_can":
                    exe = self._build_r1_r2_exe(mutated, f"mut_{mname}")
                    res = subprocess.run([str(exe), "can_take"], capture_output=True, text=True)
                    killed = res.returncode != 0
                elif kind == "r3_exec":
                    exe = self._build_r3_exec_exe(mutated, f"mut_{mname}")
                    res = subprocess.run([str(exe)], capture_output=True, text=True)
                    killed = res.returncode != 0
                elif kind == "r4_res":
                    exe = self._build_r4_reserve_exe(mutated, f"mut_{mname}")
                    killed = len(self._run_r4_reserve_cct(exe)) > 0
                elif kind == "r5_load":
                    exe = self._build_r5_load_exe(mutated, f"mut_{mname}")
                    killed = len(self._run_r5_load_cct(exe)) > 0
                else:
                    self.fail(f"Unknown mutant harness kind {kind}")
                self.assertTrue(killed, f"Dynamic mutant {mname} SURVIVED!")


if __name__ == "__main__":
    unittest.main()
