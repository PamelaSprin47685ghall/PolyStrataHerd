#!/usr/bin/env python3
"""
Wave X9-B2 Independent Adversarial QA Suite (Constrained Combinatorial Testing + Algorithm G):
  Scope:
    1) `HERD_MUSA_DRAFT_BLK40_U4` default promotion to selective mode 2 (`seams.cpp::musa_upload_as`
       & `musa_upload_as_sym_tp2`): keeps `nextn.eh_proj` & `blk.40.hc_*` (hc_mode=8) strictly U8
       while defaulting `blk.40.{attn_q, attn_output, *_shexp}` to U4, with explicit rollback on
       `HERD_MUSA_DRAFT_BLK40_U4=0` / `HERD_MUSA_DRAFT_DENSE_U8=1`.
    2) 8-Pointer DRW2B staging extension:
       - `musa_sym_pp.hpp`: `SymMtpHPtrs8` + `sym_pp_stage_drw2b_hptrs` (MUSA + host fallback)
       - `musa_sym_pp.hip`: 2-slot ping-pong `8 * sizeof(const float*)` fixed device table +
         event sync/record/unusable/teardown + `sym_mtp_eh_concat_dptrs` relaxed to `m <= 8`
       - `imma_repack.hip`: `imma_u8_eh_concat_compact_4096_dptrs` relaxed to `rows <= 8`
         (preserving `total_rows = rows * hc <= 32`)
    3) `HERD_MUSA_DRW2B` fail-closed switch (`musa_drw2b_enabled`) + `sym_pp_draft_rows_and_batch_fused_argmax`
       ('DR2B' 0x44523242 single-graph merge of DRWB + DRBT with RAII 7-pointer shift restoration)
    4) `musa_sym_pp_bgen_mtp_packed_tiktok` integration: zero-lost-KV & zero-duplicate-KV fallback
       (including exact `pos_old + 1` rollback safety when falling back to DRWB/draft_rows after
       `seq_pos_ref += kept`), `prof.gpu(bp::Gpu::dr, ...)` accounting on BOTH DRWB and DRW2B,
       and backward-compatible preservation of `sym_pp_draft_rows_batch` & `sym_pp_draft_batch_fused_argmax`.

Ordered Requirements (preserving precedence & dependency order, N = 5):
  R1: R1_BLK40_U4_DEFAULT_AND_NEXTN_GUARD
  R2: R2_DRW2B_ENV_FAIL_CLOSED_AND_STATIC_WIRING
  R3: R3_DRW2B_PACKED_STATE_MACHINE_AND_NO_LOST_KV
  R4: R4_DRW2B_WKEY_AND_PTR_LAYOUT_EXACTNESS
  R5: R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

100% local verification via g++ -std=c++20 real-source extraction & execution (never touches remote GPU).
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
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
SYM_PP_HPP = ROOT / "features/grouped-moe/src/musa_sym_pp.hpp"
SYM_PP_HIP = ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_BLK40_U4_DEFAULT_AND_NEXTN_GUARD",
    "R2_DRW2B_ENV_FAIL_CLOSED_AND_STATIC_WIRING",
    "R3_DRW2B_PACKED_STATE_MACHINE_AND_NO_LOST_KV",
    "R4_DRW2B_WKEY_AND_PTR_LAYOUT_EXACTNESS",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

# Compact CCT coverage manifest mapping each test to ordered requirement subset & Algorithm G axes.
CCT_COVERAGE_MANIFEST: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    (
        "test_r1_blk40_u4_default_and_nextn_guard",
        (ORDERED_REQS[0],),
        "11 env combos x 2 hc_modes x 9 tensors x {single, tp2} via live C++20 subprocesses",
    ),
    (
        "test_r2_drw2b_env_fail_closed_and_static_wiring",
        (ORDERED_REQS[1],),
        "14 HERD_MUSA_DRW2B env values + 8-ptr musa_sym_pp/imma_repack C++20 live + seams static wiring",
    ),
    (
        "test_r3_drw2b_packed_state_machine_and_no_lost_kv",
        (ORDERED_REQS[1], ORDERED_REQS[2]),
        "15 packed_tiktok live C++20 state-machine witnesses (B=4/8, hit/miss/fail/fallback/EOS/max_ctx/non_sub/multi-beat)",
    ),
    (
        "test_r4_drw2b_wkey_and_ptr_layout_exactness",
        (ORDERED_REQS[1], ORDERED_REQS[3]),
        "17 live DRW2B layout/wkey/shift/RAII witnesses + 15 fail-closed guards + 2 adversarial OOB/DMA-race witnesses",
    ),
    (
        "test_r5_adversarial_single_fault_mutants",
        ORDERED_REQS,
        "17 surgical single-fault mutants (M01..M17) killed across R1..R4",
    ),
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x9b2_drw2b_blk40_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: C/C++ Comment Stripping, Preprocessor Slicing & Extraction Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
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


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif on __MUSA_BUILD__ / __MUSA_ARCH__."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, cur_active, any_taken)

    def eval_expr(expr: str) -> Optional[bool]:
        s = expr.strip()
        s = re.sub(r"//.*", "", s)
        s = re.sub(r"/\*.*?\*/", "", s).strip()
        if not any(k in s for k in ("__MUSA_BUILD__", "__MUSA_ARCH__")):
            return None
        s = re.sub(
            r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
            lambda m: "1" if m.group(1) in macros else "0",
            s,
        )
        s = re.sub(
            r"defined\s+([A-Za-z_]\w*)",
            lambda m: "1" if m.group(1) in macros else "0",
            s,
        )
        for k, v in macros.items():
            s = re.sub(rf"\b{k}\b", str(v), s)
        s = re.sub(r"\b[A-Za-z_]\w*\b", "0", s)
        s = s.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(s, {"__builtins__": {}}, {}))
        except Exception:
            return None

    for ln in lines:
        s = ln.lstrip()
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", s)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", s)
            m_if = re.match(r"#\s*if\s+(.*)", s)
            m_elif = re.match(r"#\s*elif\s+(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            parent_act = all(x[1] for x in stack) if stack else True
            if m_ifdef:
                name = m_ifdef.group(1)
                if name in ("__MUSA_BUILD__", "__MUSA_ARCH__"):
                    cond = name in macros
                    stack.append((parent_act, parent_act and cond, cond))
                else:
                    stack.append((parent_act, parent_act, True))
                    if parent_act:
                        out.append(ln)
                continue
            if m_ifndef:
                name = m_ifndef.group(1)
                if name in ("__MUSA_BUILD__", "__MUSA_ARCH__"):
                    cond = name not in macros
                    stack.append((parent_act, parent_act and cond, cond))
                else:
                    stack.append((parent_act, parent_act, True))
                    if parent_act:
                        out.append(ln)
                continue
            if m_if:
                res = eval_expr(m_if.group(1))
                if res is not None:
                    stack.append((parent_act, parent_act and res, res))
                else:
                    stack.append((parent_act, parent_act, True))
                    if parent_act:
                        out.append(ln)
                continue
            if m_elif and stack:
                p_act, _, taken = stack.pop()
                res = eval_expr(m_elif.group(1))
                if res is not None:
                    now = p_act and (not taken) and res
                    stack.append((p_act, now, taken or res))
                else:
                    stack.append((p_act, p_act, True))
                    if p_act:
                        out.append(ln)
                continue
            if m_else and stack:
                p_act, _, taken = stack.pop()
                now = p_act and (not taken)
                stack.append((p_act, now, True))
                continue
            if m_endif and stack:
                stack.pop()
                continue
        if all(x[1] for x in stack) if stack else True:
            out.append(ln)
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
    raise ValueError(f"Unmatched {open_ch} at {open_pos}")


@dataclass
class FuncDef:
    name: str
    full: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function(src: str, name: str, required: bool = False) -> Optional[FuncDef]:
    """Extract a free C++ function definition (skipping forward declarations)."""
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>, \t*&]*?\s+)?\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Verify identifier is not part of a return statement / call inside a body by checking
        # that its opening line does not start with control keywords or punctuation.
        line_start = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[line_start : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lparen = m.end() - 1
        try:
            rparen = find_matching(src, lparen, "(", ")")
        except ValueError:
            continue
        tail = src[rparen + 1 :]
        m_brace = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching(src, lbrace, "{", "}")
        # Include any immediately preceding template<...> line if present
        start = line_start
        prev_nl = src.rfind("\n", 0, max(0, start - 1))
        prev_line = src[prev_nl + 1 : start].strip() if prev_nl >= 0 else ""
        if prev_line.startswith("template"):
            start = prev_nl + 1
        return FuncDef(
            name=name,
            full=src[start : rbrace + 1],
            header=src[start:lbrace],
            params=src[lparen + 1 : rparen],
            body=src[lbrace + 1 : rbrace],
            start=start,
            end=rbrace + 1,
        )
    if required:
        raise AssertionError(f"Function definition `{name}` not found")
    return None


def split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    d_paren = d_angle = d_brace = d_brack = 0
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = s[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(s[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            d_paren += 1
        elif c == ")":
            d_paren -= 1
        elif c == "<":
            d_angle += 1
        elif c == ">":
            d_angle = max(0, d_angle - 1)
        elif c == "{":
            d_brace += 1
        elif c == "}":
            d_brace -= 1
        elif c == "[":
            d_brack += 1
        elif c == "]":
            d_brack -= 1
        if c == sep and d_paren == 0 and d_angle == 0 and d_brace == 0 and d_brack == 0:
            parts.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    if cur or parts:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def compile_cpp20(code: str, tag: str) -> pathlib.Path:
    h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    bin_path = BUILD_CACHE / f"{tag}_{h}.bin"
    if bin_path.exists():
        return bin_path
    src_path.write_text(code, encoding="utf-8")
    tmp_bin = BUILD_CACHE / f"{tag}_{h}_{os.getpid()}.tmp"
    cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-variable",
           "-Wno-unused-but-set-variable", str(src_path), "-o", str(tmp_bin)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"C++20 compile failed for {tag} ({src_path}):\n"
            f"CMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr[:4000]}"
        )
    os.replace(tmp_bin, bin_path)
    return bin_path


# =============================================================================
# Section 2: R1 Live C++20 Extraction & Matrix Evaluator (`musa_upload_as` + TP2)
# =============================================================================

BLK40_TENSORS: Tuple[Tuple[str, str], ...] = (
    ("nextn.eh_proj.weight", "q4_K"),
    ("blk.40.attn_q.weight", "q4_K"),
    ("blk.40.attn_output.weight", "q4_K"),
    ("blk.40.ffn_gate_shexp.weight", "bf16"),
    ("blk.40.ffn_up_shexp.weight", "bf16"),
    ("blk.40.ffn_down_shexp.weight", "bf16"),
    ("blk.40.hc_attn_down.weight", "bf16"),
    ("blk.40.ffn_gate_inp.weight", "f32"),
    ("blk.40.attn_k.weight", "bf16"),
)

# Expected use_u4 bitmask per (mode, hc_mode) across BLK40_TENSORS:
#   mode=0: legacy HERD_MUSA_DRAFT_DENSE_U8=0 -> nextn.eh_proj & blk.40 dense all U4
#   mode=1: full draft U8 lock (HERD_MUSA_DRAFT_BLK40_U4=0 or HERD_MUSA_DRAFT_DENSE_U8=1) -> all draft U8
#   mode=2: selective blk.40 U4 (Wave X9-B2 default!) -> nextn.eh_proj strictly U8, blk.40 q/o/shexp U4
def expected_u4_for(tensor_name: str, gtype: str, mode: int, hc_mode: int, is_tp2: bool) -> bool:
    if tensor_name == "nextn.eh_proj.weight":
        return mode == 0
    if tensor_name in (
        "blk.40.attn_q.weight",
        "blk.40.attn_output.weight",
        "blk.40.ffn_gate_shexp.weight",
        "blk.40.ffn_up_shexp.weight",
        "blk.40.ffn_down_shexp.weight",
    ):
        return mode != 1
    if tensor_name == "blk.40.hc_attn_down.weight":
        if is_tp2:
            # In musa_upload_as_sym_tp2, is_hc tensors are not row/col split; the tp2 helper
            # checks is_large_u4_cand (which does not include hc_attn_down in bf16).
            return False
        if mode == 1:
            return False
        return hc_mode == 4
    # ffn_gate_inp (router) and attn_k (bf16 non-shexp/non-q/o) stay U8
    return False


# Algorithm G coordinate table for R1 (aligned to Wave X9-B S80 real-hardware A/B:
# default stays mode 1 to avoid WO_PERHEAD128+BLK40_U4 MTP acceptance collapse;
# opt-in mode 2 via HERD_MUSA_DRAFT_BLK40_U4=1 or HERD_MUSA_DRAFT_DENSE_U8=eh):
# (label, env_overrides, expected_draft_dense_u8_mode)
R1_ENV_COORDS: Tuple[Tuple[str, Dict[str, Optional[str]], int], ...] = (
    ("default_unset",         {},                                                                 1),
    ("blk40_u4_1",            {"HERD_MUSA_DRAFT_BLK40_U4": "1"},                                  2),
    ("blk40_u4_0",            {"HERD_MUSA_DRAFT_BLK40_U4": "0"},                                  1),
    ("blk40_u4_empty",        {"HERD_MUSA_DRAFT_BLK40_U4": ""},                                   1),
    ("dense_u8_0",            {"HERD_MUSA_DRAFT_DENSE_U8": "0"},                                  0),
    ("dense_u8_1",            {"HERD_MUSA_DRAFT_DENSE_U8": "1"},                                  1),
    ("dense_u8_eh",           {"HERD_MUSA_DRAFT_DENSE_U8": "eh"},                                 2),
    ("conflict_blk40_0_eh",   {"HERD_MUSA_DRAFT_BLK40_U4": "0", "HERD_MUSA_DRAFT_DENSE_U8": "eh"}, 1),
    ("conflict_blk40_1_u8_1", {"HERD_MUSA_DRAFT_BLK40_U4": "1", "HERD_MUSA_DRAFT_DENSE_U8": "1"}, 2),
    ("dense_u8_trunc_e",      {"HERD_MUSA_DRAFT_DENSE_U8": "e"},                                  1),
    ("dense_u8_bogus",        {"HERD_MUSA_DRAFT_DENSE_U8": "bogus"},                              1),
)


def extract_upload_as_decision_blocks(seams_clean: str) -> Tuple[str, str, str]:
    """Extract verbatim mode-selection block, single-GPU use_u4 block, and TP2 use_u4_s block."""
    up = extract_function(seams_clean, "musa_upload_as", required=True)
    assert up is not None
    b = up.body
    m_mode = re.search(
        r"(const\s+bool\s+is_output\s*=[\s\S]*?const\s+bool\s+draft_dense_u8_on\s*=[^;]+;)",
        b,
    )
    if not m_mode:
        raise AssertionError("R1_EXTRACT_MODE_BLOCK_MISSING: could not locate draft_dense_u8_mode block in musa_upload_as")
    m_u4 = re.search(
        r"(const\s+bool\s+is_large_u4_candidate\s*=[\s\S]*?bool\s+use_u4\s*=\s*false\s*;[\s\S]*?if\s*\(\s*u4_dense_on[\s\S]*?\})",
        b,
    )
    if not m_u4:
        raise AssertionError("R1_EXTRACT_USE_U4_MISSING: could not locate use_u4 block in musa_upload_as")

    tp2 = extract_function(seams_clean, "musa_upload_as_sym_tp2", required=True)
    assert tp2 is not None
    m_tp2_u4 = re.search(
        r"(const\s+bool\s+is_large_u4_cand\s*=[\s\S]*?bool\s+use_u4_s\s*=\s*false\s*;[\s\S]*?if\s*\(\s*u4_dense_on[\s\S]*?\})",
        tp2.body,
    )
    if not m_tp2_u4:
        raise AssertionError("R1_EXTRACT_TP2_U4_MISSING: could not locate use_u4_s block in musa_upload_as_sym_tp2")

    return m_mode.group(1), m_u4.group(1), m_tp2_u4.group(1)


def run_r1_upload_as_matrix(seams_src: str, tag: str = "r1_upload_as") -> List[str]:
    """Compile real musa_upload_as + sym_tp2 decision slices into C++20 and evaluate all R1 coordinates."""
    errs: List[str] = []
    clean = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    try:
        mode_blk, u4_blk, tp2_blk = extract_upload_as_decision_blocks(clean)
    except AssertionError as exc:
        return [str(exc)]

    cpp = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr int ggml_f32  = 0;
constexpr int ggml_q4_K = 12;
constexpr int ggml_bf16 = 30;

struct Engine {{ int n_layer_ = 40; }};
struct TensorInfo {{ int type = 0; }};
namespace gm {{
static inline bool imma_u4_eligible_shape(int, int) {{ return true; }}
}}

static void eval_one(const std::string& name, int gtype, int hc_mode, int& out_mode, bool& out_single, bool& out_tp2) {{
    Engine e_obj;
    Engine* e = &e_obj;
    TensorInfo t_obj{{gtype}};
    const TensorInfo* t = &t_obj;
    const bool u4_dense_on = true;
    const bool all_u4_on = true;
    const int output_mode = 4;
    const int64_t n_in = 2048;
    const int n_out_pad = 2048;

    {mode_blk}

    out_mode = draft_dense_u8_mode;

    {u4_blk}
    out_single = use_u4;

    {tp2_blk}
    out_tp2 = use_u4_s;
}}

int main() {{
    struct TSpec {{ const char* name; int gtype; }};
    const TSpec specs[] = {{
        {{"nextn.eh_proj.weight", ggml_q4_K}},
        {{"blk.40.attn_q.weight", ggml_q4_K}},
        {{"blk.40.attn_output.weight", ggml_q4_K}},
        {{"blk.40.ffn_gate_shexp.weight", ggml_bf16}},
        {{"blk.40.ffn_up_shexp.weight", ggml_bf16}},
        {{"blk.40.ffn_down_shexp.weight", ggml_bf16}},
        {{"blk.40.hc_attn_down.weight", ggml_bf16}},
        {{"blk.40.ffn_gate_inp.weight", ggml_f32}},
        {{"blk.40.attn_k.weight", ggml_bf16}},
    }};
    for (int hc_mode : {{8, 4}}) {{
        for (const auto& sp : specs) {{
            int mode = -1;
            bool u4_s = false, u4_tp2 = false;
            eval_one(sp.name, sp.gtype, hc_mode, mode, u4_s, u4_tp2);
            std::printf("%d %s %d %d %d\\n", hc_mode, sp.name, mode, u4_s ? 1 : 0, u4_tp2 ? 1 : 0);
        }}
    }}
    return 0;
}}
"""
    bin_path = compile_cpp20(cpp, tag)

    base_env = {k: v for k, v in os.environ.items()
                if k not in ("HERD_MUSA_DRAFT_BLK40_U4", "HERD_MUSA_DRAFT_DENSE_U8")}

    for label, overrides, exp_mode in R1_ENV_COORDS:
        env = dict(base_env)
        for k, v in overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            errs.append(f"R1_PROC_CRASH [{label}]: rc={res.returncode} stderr={res.stderr.strip()}")
            continue
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if len(lines) != 2 * len(BLK40_TENSORS):
            errs.append(f"R1_OUTPUT_LEN [{label}]: expected {2*len(BLK40_TENSORS)} lines, got {len(lines)}")
            continue
        tmap = dict(BLK40_TENSORS)
        for ln in lines:
            hc_s, tname, got_mode_s, got_u4_s, got_tp2_s = ln.split()
            hc_mode = int(hc_s)
            got_mode = int(got_mode_s)
            got_u4 = bool(int(got_u4_s))
            got_tp2 = bool(int(got_tp2_s))
            if got_mode != exp_mode:
                errs.append(
                    f"R1_MODE_MISMATCH [{label}]: expected draft_dense_u8_mode={exp_mode}, got {got_mode}"
                )
            exp_single = expected_u4_for(tname, tmap[tname], exp_mode, hc_mode, is_tp2=False)
            exp_tp2 = expected_u4_for(tname, tmap[tname], exp_mode, hc_mode, is_tp2=True)
            if got_u4 != exp_single:
                code = "R1_NEXTN_EH_CRUSHED" if (tname == "nextn.eh_proj.weight" and got_u4) else "R1_SINGLE_U4_MISMATCH"
                errs.append(f"{code} [{label}/hc={hc_mode}/{tname}]: expected use_u4={exp_single}, got {got_u4}")
            if got_tp2 != exp_tp2:
                code = "R1_TP2_NEXTN_EH_CRUSHED" if (tname == "nextn.eh_proj.weight" and got_tp2) else "R1_TP2_U4_MISMATCH"
                errs.append(f"{code} [{label}/hc={hc_mode}/{tname}]: expected use_u4_s={exp_tp2}, got {got_tp2}")
    return errs


# =============================================================================
# Section 3: R2 Fail-Closed `HERD_MUSA_DRW2B`, 8-Ptr Live Tests & Static Wiring
# =============================================================================

R2_DRW2B_ENV_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 1),
    ("empty", "", 1),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("two", "2", None),
    ("true_str", "true", None),
    ("false_str", "false", None),
    ("yes_str", "yes", None),
    ("no_str", "no", None),
    ("ten", "10", None),
    ("zero_one", "01", None),
    ("lead_space", " 1", None),
    ("trail_space", "1 ", None),
    ("neg_one", "-1", None),
)


def run_r2_drw2b_env_fail_closed(seams_src: str, tag: str = "r2_drw2b_env") -> List[str]:
    clean = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    fn = extract_function(clean, "musa_drw2b_enabled", required=False)
    if fn is None:
        return ["R2_DRW2B_ENV_FUNC_MISSING: musa_drw2b_enabled() not defined in seams.cpp"]

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{fn.full}

int main() {{
    const bool on = musa_drw2b_enabled();
    std::printf("%d\\n", on ? 1 : 0);
    return 0;
}}
"""
    bin_path = compile_cpp20(cpp, tag)
    errs: List[str] = []
    base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_DRW2B"}

    for label, val, exp_bit in R2_DRW2B_ENV_CASES:
        env = dict(base_env)
        if val is not None:
            env["HERD_MUSA_DRW2B"] = val
        res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
        if exp_bit is not None:
            if res.returncode != 0:
                errs.append(f"R2_ENV_VALID_CRASHED [{label}={val!r}]: rc={res.returncode} stderr={res.stderr.strip()}")
            elif res.stdout.strip() != str(exp_bit):
                errs.append(f"R2_ENV_VALID_WRONG [{label}={val!r}]: expected {exp_bit}, got {res.stdout.strip()!r}")
        else:
            aborted = (res.returncode == -signal.SIGABRT) or (res.returncode == 128 + signal.SIGABRT)
            if not aborted:
                errs.append(
                    f"R2_ENV_INVALID_NO_ABORT [{label}={val!r}]: expected SIGABRT, got rc={res.returncode} stdout={res.stdout.strip()!r}"
                )
            elif "HERD_MUSA_DRW2B" not in res.stderr:
                errs.append(
                    f"R2_ENV_INVALID_STDERR_MISSING_NAME [{label}={val!r}]: stderr missing HERD_MUSA_DRW2B: {res.stderr.strip()!r}"
                )
    return errs


def run_r2_8ptr_live_and_static(
    sym_hpp_src: str, sym_hip_src: str, repack_hip_src: str, tag: str = "r2_8ptr"
) -> List[str]:
    errs: List[str] = []

    # 1) Header dual-view check: SymMtpHPtrs8 + sym_pp_stage_drw2b_hptrs in BOTH MUSA and host fallback
    for view_name, macros in (("MUSA", {"__MUSA_BUILD__": 1}), ("HOST_FALLBACK", {})):
        hv = strip_comments(preprocess_view(sym_hpp_src, macros))
        if not re.search(r"struct\s+SymMtpHPtrs8\s*\{\s*const\s+float\s*\*\s*p\s*\[\s*8\s*\]\s*;\s*\}\s*;", hv):
            errs.append(f"R2_HPP_MISSING_HPTRS8 [{view_name}]: musa_sym_pp.hpp missing `struct SymMtpHPtrs8 {{ const float* p[8]; }};`")
        if not re.search(
            r"bool\s+sym_pp_stage_drw2b_hptrs\s*\(\s*int[^,]*,\s*const\s+SymMtpHPtrs8\s*&[^,]*,\s*int[^,]*,\s*void\s*\*[^,]*,\s*const\s+float\s*\*\s*const\s*\*\*",
            hv,
        ):
            errs.append(f"R2_HPP_MISSING_STAGE_DRW2B [{view_name}]: musa_sym_pp.hpp missing `sym_pp_stage_drw2b_hptrs(...)`")

    # 2) musa_sym_pp.hip live C++20 verification of sym_pp_stage_drw2b_hptrs & sym_mtp_eh_concat_dptrs
    hip_clean = strip_comments(preprocess_view(sym_hip_src, {"__MUSA_BUILD__": 1}))
    fn_stage = extract_function(hip_clean, "sym_pp_stage_drw2b_hptrs", required=False)
    fn_concat = extract_function(hip_clean, "sym_mtp_eh_concat_dptrs", required=False)
    if fn_stage is None:
        errs.append("R2_HIP_MISSING_STAGE_DRW2B: sym_pp_stage_drw2b_hptrs not defined in musa_sym_pp.hip")
    if fn_concat is None:
        errs.append("R2_HIP_MISSING_CONCAT_DPTRS: sym_mtp_eh_concat_dptrs not defined in musa_sym_pp.hip")

    # Verify teardown cleans up drw2b (or enlarged 8-ptr shared) allocations
    has_drw2b_rt = bool(re.search(r"\bd_drw2b_hptrs\b", hip_clean))
    if has_drw2b_rt:
        if not re.search(r"cudaFree\s*\(\s*rt\.d_drw2b_hptrs", hip_clean) or not re.search(
            r"cudaFreeHost\s*\(\s*rt\.h_drw2b_hptrs", hip_clean
        ):
            errs.append("R2_HIP_DRW2B_TEARDOWN_LEAK: d_drw2b_hptrs / h_drw2b_hptrs missing teardown cudaFree/cudaFreeHost")
    else:
        # If sharing d_drbt_hptrs, allocation MUST be >= 8u * sizeof(const float*)!
        if not re.search(r"cudaMalloc\s*\(\s*&dp\s*,\s*8u?\s*\*\s*sizeof\s*\(\s*const\s+float\s*\*\s*\)", hip_clean):
            errs.append("R2_HIP_SHARED_HPTRS_TOO_SMALL: shared d_drbt_hptrs allocation is < 8 pointers!")

    if fn_stage is not None and fn_concat is not None:
        fn_buf = extract_function(hip_clean, "sym_pp_drw2b_hptrs_buf", required=False)
        if fn_buf is None:
            fn_buf = extract_function(hip_clean, "sym_pp_drbt_hptrs_buf", required=False)
        if fn_buf is None:
            errs.append("R2_HIP_MISSING_HPTRS_BUF: neither sym_pp_drw2b_hptrs_buf nor sym_pp_drbt_hptrs_buf found")
        else:
            # Convert kernel triple-chevron launch in sym_mtp_eh_concat_dptrs into mock call
            concat_cpp = re.sub(
                r"sym_mtp_eh_concat_dptrs_kernel\s*<<<\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*(.*?)\s*>>>\s*\(",
                r"mock_eh_concat_dptrs_launch(\1, \2, \3, \4, ",
                fn_concat.full,
                flags=re.DOTALL,
            )
            cpp_sym = f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorInvalidValue = 1;
constexpr int cudaHostAllocDefault = 0;
constexpr int cudaEventDisableTiming = 2;
constexpr int cudaMemcpyHostToDevice = 1;
enum cudaStreamCaptureStatus {{ cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 }};

struct MockCuda {{
    bool capturing = false;
    bool fail_event_record = false;
    int sync_count = 0;
    int record_count = 0;
    int h2d_count = 0;
    size_t last_h2d_bytes = 0;
    size_t last_malloc_bytes = 0;
    size_t last_host_alloc_bytes = 0;
    const float* last_h2d_ptrs[8] = {{}};
    int concat_launches = 0;
    unsigned last_grid = 0;
    int last_hc = 0;
    void reset_counters() {{
        sync_count = record_count = h2d_count = concat_launches = 0;
        last_h2d_bytes = 0;
        last_grid = 0;
        last_hc = 0;
        std::memset(last_h2d_ptrs, 0, sizeof(last_h2d_ptrs));
    }}
}} g_mc;

struct MockEvent {{ int id = 0; }};
static int g_ev_seq = 1;

static cudaError_t cudaGetDevice(int* d) {{ *d = 1; return cudaSuccess; }}
static cudaError_t cudaSetDevice(int) {{ return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {{
    *st = g_mc.capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}}
template <typename T>
static cudaError_t cudaMalloc(T** p, size_t bytes) {{
    g_mc.last_malloc_bytes = bytes;
    *p = static_cast<T*>(std::calloc(1, bytes));
    return *p ? cudaSuccess : cudaErrorInvalidValue;
}}
template <typename T>
static cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned) {{
    g_mc.last_host_alloc_bytes = bytes;
    *p = static_cast<T*>(std::calloc(1, bytes));
    return *p ? cudaSuccess : cudaErrorInvalidValue;
}}
static cudaError_t cudaFree(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaFreeHost(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) {{
    *ev = new MockEvent{{g_ev_seq++}};
    return cudaSuccess;
}}
static cudaError_t cudaEventDestroy(cudaEvent_t ev) {{ delete static_cast<MockEvent*>(ev); return cudaSuccess; }}
static cudaError_t cudaEventSynchronize(cudaEvent_t) {{ ++g_mc.sync_count; return cudaSuccess; }}
static cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {{
    if (g_mc.fail_event_record) return cudaErrorInvalidValue;
    ++g_mc.record_count;
    return cudaSuccess;
}}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, cudaStream_t) {{
    // Guard against OOB copy beyond allocated device table!
    if (bytes > g_mc.last_malloc_bytes) {{
        std::fprintf(stderr, "OOB_H2D bytes=%zu > alloc=%zu\\n", bytes, g_mc.last_malloc_bytes);
        return cudaErrorInvalidValue;
    }}
    std::memcpy(dst, src, bytes);
    ++g_mc.h2d_count;
    g_mc.last_h2d_bytes = bytes;
    size_t nptr = bytes / sizeof(const float*);
    if (nptr > 8) nptr = 8;
    std::memcpy(g_mc.last_h2d_ptrs, src, nptr * sizeof(const float*));
    return cudaSuccess;
}}

struct SymMtpHPtrs8 {{ const float* p[8]; }};
struct SymRt {{
    const float** d_drbt_hptrs[2] = {{nullptr, nullptr}};
    const float** h_drbt_hptrs[2] = {{nullptr, nullptr}};
    cudaEvent_t ev_drbt_hptrs[2] = {{nullptr, nullptr}};
    bool ev_drbt_hptrs_armed[2] = {{false, false}};
    bool drbt_hptrs_unusable[2] = {{false, false}};
    const float** d_drw2b_hptrs[2] = {{nullptr, nullptr}};
    const float** h_drw2b_hptrs[2] = {{nullptr, nullptr}};
    cudaEvent_t ev_drw2b_hptrs[2] = {{nullptr, nullptr}};
    bool ev_drw2b_hptrs_armed[2] = {{false, false}};
    bool drw2b_hptrs_unusable[2] = {{false, false}};
}};
static SymRt g_rt;
static SymRt& sym_rt() {{ return g_rt; }}
static bool sym_pp_is_ready() {{ return true; }}

static void mock_eh_concat_dptrs_launch(unsigned grid, unsigned, unsigned, cudaStream_t,
                                        const float*, const float* const*, const float*, const float*,
                                        float*, int, int hc, float) {{
    ++g_mc.concat_launches;
    g_mc.last_grid = grid;
    g_mc.last_hc = hc;
}}

{fn_buf.full}
{fn_stage.full}
{concat_cpp}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ std::fprintf(stderr, "FAIL: %s\\n", msg); return 1; }} }} while (0)

int main() {{
    int dummy_st = 1;
    void* st1 = &dummy_st;
    float dummy_buf[16];
    SymMtpHPtrs8 hp{{}};
    for (int i = 0; i < 8; ++i) hp.p[i] = &dummy_buf[i];
    const float* const* out_d = nullptr;

    // 1) Invalid counts rejected with 0 H2D
    for (int bad : {{-1, 0, 9, 16}}) {{
        g_mc.reset_counters();
        CHECK(!sym_pp_stage_drw2b_hptrs(0, hp, bad, st1, &out_d), "bad count must return false");
        CHECK(g_mc.h2d_count == 0, "bad count must perform 0 H2D");
    }}

    // 2) Valid counts 1..8 succeed and copy exact pointers
    for (int cnt : {{1, 3, 4, 5, 8}}) {{
        g_mc.reset_counters();
        out_d = nullptr;
        CHECK(sym_pp_stage_drw2b_hptrs(0, hp, cnt, st1, &out_d), "valid count must succeed");
        CHECK(out_d != nullptr, "out_d must be non-null");
        CHECK(g_mc.h2d_count == 1, "expected 1 H2D");
        CHECK(g_mc.last_h2d_bytes == size_t(cnt) * sizeof(const float*), "H2D bytes must match count*sizeof(ptr)");
        CHECK(g_mc.last_malloc_bytes >= 8u * sizeof(const float*), "device table must allocate >= 8 ptrs");
        for (int i = 0; i < cnt; ++i) CHECK(out_d[i] == hp.p[i], "staged ptr mismatch");
    }}

    // 3) Ping-pong slot synchronization: reusing slot 0 MUST sync event before overwrite; slot 1 first use syncs 0
    g_mc.reset_counters();
    CHECK(sym_pp_stage_drw2b_hptrs(1, hp, 6, st1, &out_d), "slot 1 first use");
    CHECK(g_mc.sync_count == 0, "slot 1 first use must not wait on unarmed event");
    g_mc.reset_counters();
    CHECK(sym_pp_stage_drw2b_hptrs(2, hp, 8, st1, &out_d), "slot 2 aliases slot 0");
    CHECK(g_mc.sync_count == 1, "reusing armed slot 0 MUST cudaEventSynchronize before overwriting pinned host buf");

    // 4) Stream capture rejection
    g_mc.capturing = true;
    g_mc.reset_counters();
    CHECK(!sym_pp_stage_drw2b_hptrs(1, hp, 4, st1, &out_d), "must reject during stream capture");
    CHECK(g_mc.h2d_count == 0, "no H2D during capture");
    g_mc.capturing = false;

    // 5) cudaEventRecord failure poisons slot as unusable
    g_mc.fail_event_record = true;
    CHECK(!sym_pp_stage_drw2b_hptrs(1, hp, 4, st1, &out_d), "event record failure must return false");
    g_mc.fail_event_record = false;
    g_mc.reset_counters();
    CHECK(!sym_pp_stage_drw2b_hptrs(1, hp, 4, st1, &out_d), "poisoned slot 1 must stay unusable");
    CHECK(g_mc.h2d_count == 0, "poisoned slot 1 must do 0 H2D");

    // 6) sym_mtp_eh_concat_dptrs relaxed to m <= 8, rejects m=0 and m=9
    float fbuf[8];
    for (int m : {{1, 4, 5, 8}}) {{
        g_mc.reset_counters();
        CHECK(sym_mtp_eh_concat_dptrs(fbuf, out_d, fbuf, fbuf, fbuf, 2048, 4, m, 1e-6f, st1), "m<=8 must succeed");
        CHECK(g_mc.concat_launches == 1 && g_mc.last_grid == unsigned(m * 4), "grid must equal m*hc");
    }}
    for (int bad_m : {{0, 9}}) {{
        g_mc.reset_counters();
        CHECK(!sym_mtp_eh_concat_dptrs(fbuf, out_d, fbuf, fbuf, fbuf, 2048, 4, bad_m, 1e-6f, st1), "m=0/9 must fail");
        CHECK(g_mc.concat_launches == 0, "bad m must do 0 launches");
    }}
    g_mc.reset_counters();
    CHECK(!sym_mtp_eh_concat_dptrs(fbuf, out_d, fbuf, fbuf, fbuf, 2048, 8, 5, 1e-6f, st1), "m*hc=40 > 32 must fail");
    CHECK(g_mc.concat_launches == 0, "m*hc>32 must do 0 launches");
    std::printf("SYM_PP_8PTR_ALL_OK\\n");
    return 0;
}}
"""
            bin_sym = compile_cpp20(cpp_sym, f"{tag}_sympp")
            res_sym = subprocess.run([str(bin_sym)], capture_output=True, text=True)
            if res_sym.returncode != 0 or "SYM_PP_8PTR_ALL_OK" not in res_sym.stdout:
                errs.append(f"R2_SYM_PP_8PTR_LIVE_FAIL: rc={res_sym.returncode} stderr={res_sym.stderr.strip()}")

    # 3) imma_repack.hip::imma_u8_eh_concat_compact_4096_dptrs live C++20 verification (rows <= 8, total_rows <= 32)
    rep_clean = strip_comments(preprocess_view(repack_hip_src, {"__MUSA_BUILD__": 1}))
    fn_dptrs = extract_function(rep_clean, "imma_u8_eh_concat_compact_4096_dptrs", required=False)
    if fn_dptrs is None:
        errs.append("R2_REPACK_MISSING_DPTRS: imma_u8_eh_concat_compact_4096_dptrs not found in imma_repack.hip")
    else:
        dptrs_cpp = re.sub(
            r"imma_u8_eh_concat_compact_4096_dptrs_kernel\s*<<<\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*(.*?)\s*>>>\s*\(",
            r"mock_eh_compact_launch(\1, \2, \3, \4, ",
            fn_dptrs.full,
        )
        cpp_rep = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using cudaStream_t = void*;
struct ImmaCompactX {{
    uint32_t* x_u32 = nullptr;
    float* x_scales = nullptr;
    uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
}};
static inline size_t imma_align16(size_t n) {{ return (n + 15u) & ~size_t(15u); }}
static inline size_t imma_compact_x_bytes(int n_in, int rows) {{
    return imma_align16(size_t(rows) * size_t(n_in)) +
           imma_align16(size_t(rows) * sizeof(float)) +
           imma_align16(size_t(rows) * sizeof(uint32_t));
}}
static inline bool imma_musa_u8_eh_compact_enabled() noexcept {{ return true; }}

static int g_launches = 0;
static unsigned g_last_grid = 0;
static void mock_eh_compact_launch(unsigned grid, unsigned, unsigned, cudaStream_t,
                                   const float*, const float* const*, const float*, const float*,
                                   uint32_t*, float*, uint32_t*, int, float) {{
    ++g_launches;
    g_last_grid = grid;
}}

{dptrs_cpp}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ std::fprintf(stderr, "FAIL: %s\\n", msg); return 1; }} }} while (0)

int main() {{
    float f[8] = {{}};
    const float* dptrs[8] = {{f, f, f, f, f, f, f, f}};
    alignas(16) uint8_t scratch[256 * 1024];
    int st_obj = 1;
    ImmaCompactX cx{{}};

    for (int rows = 1; rows <= 8; ++rows) {{
        g_launches = 0;
        cx = {{}};
        CHECK(imma_u8_eh_concat_compact_4096_dptrs(f, dptrs, f, f, 2048, 4, rows, 1e-6f,
                                                   scratch, sizeof(scratch), &st_obj, &cx),
              "rows in 1..8 with hc=4 must succeed (enables B=8 DRW2B!)");
        CHECK(g_launches == 1 && g_last_grid == unsigned(rows * 4), "grid must equal rows*4");
        CHECK(cx.rows == rows * 4 && cx.n_in == 4096, "cx metadata mismatch");
    }}
    // rows=9 rejected
    g_launches = 0;
    CHECK(!imma_u8_eh_concat_compact_4096_dptrs(f, dptrs, f, f, 2048, 4, 9, 1e-6f,
                                                scratch, sizeof(scratch), &st_obj, &cx),
          "rows=9 must be rejected");
    CHECK(g_launches == 0, "rows=9 must do 0 launches");
    // total_rows = 5*8 = 40 > 32 rejected
    CHECK(!imma_u8_eh_concat_compact_4096_dptrs(f, dptrs, f, f, 2048, 8, 5, 1e-6f,
                                                scratch, sizeof(scratch), &st_obj, &cx),
          "total_rows=40 > 32 must be rejected");
    // scratch too small rejected
    size_t need = imma_compact_x_bytes(4096, 32);
    CHECK(!imma_u8_eh_concat_compact_4096_dptrs(f, dptrs, f, f, 2048, 4, 8, 1e-6f,
                                                scratch, need - 1, &st_obj, &cx),
          "scratch need-1 must fail");
    CHECK(g_launches == 0, "rejected calls must do 0 launches");
    std::printf("REPACK_DPTRS_8ROW_OK\\n");
    return 0;
}}
"""
        bin_rep = compile_cpp20(cpp_rep, f"{tag}_repack")
        res_rep = subprocess.run([str(bin_rep)], capture_output=True, text=True)
        if res_rep.returncode != 0 or "REPACK_DPTRS_8ROW_OK" not in res_rep.stdout:
            errs.append(f"R2_REPACK_DPTRS_LIVE_FAIL: rc={res_rep.returncode} stderr={res_rep.stderr.strip()}")

    return errs


def audit_r2_seams_static_wiring(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))

    # 1) Weak C ABI declarations for turboquant-kv DRW2B hooks
    if not re.search(
        r'extern\s+"C"\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*bool\s+herd_q4_drw2b_prep_all\s*\('
        r'|extern\s+"C"\s+bool\s+herd_q4_drw2b_prep_all\s*\([^)]*\)\s*(?:noexcept\s*)?__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)',
        clean,
    ):
        errs.append("R2_SEAMS_MISSING_WEAK_PREP_ALL: seams.cpp missing weak extern \"C\" herd_q4_drw2b_prep_all")
    if not re.search(
        r'extern\s+"C"\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*void\s+herd_q4_drw2b_attend_sub\s*\('
        r'|extern\s+"C"\s+void\s+herd_q4_drw2b_attend_sub\s*\([^)]*\)\s*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)',
        clean,
    ):
        errs.append("R2_SEAMS_MISSING_WEAK_ATTEND_SUB: seams.cpp missing weak extern \"C\" herd_q4_drw2b_attend_sub")

    # 2) Preserve legacy DRWB and DRBT definitions untouched in availability
    if extract_function(clean, "sym_pp_draft_rows_batch", required=False) is None:
        errs.append("R2_SEAMS_DRWB_DELETED: sym_pp_draft_rows_batch must remain preserved for fallback & legacy tests")
    if extract_function(clean, "sym_pp_draft_batch_fused_argmax", required=False) is None:
        errs.append("R2_SEAMS_DRBT_DELETED: sym_pp_draft_batch_fused_argmax must remain preserved for fallback & legacy tests")

    # 3) DRW2B function static invariants
    drw2b = extract_function(clean, "sym_pp_draft_rows_and_batch_fused_argmax", required=False)
    if drw2b is None:
        errs.append("R2_SEAMS_DRW2B_MISSING: sym_pp_draft_rows_and_batch_fused_argmax not found in seams.cpp")
    else:
        b = drw2b.body
        if "0x44523242" not in b:
            errs.append("R2_DRW2B_WKEY_NS_MISSING: DRW2B wkey must use namespace 0x44523242 ('DR2B')")
        if "buf_rows_" not in b:
            errs.append("R2_DRW2B_MISSING_BUF_ROWS_GUARD: DRW2B missing tot_m <= e->buf_rows_ OOB guard")
        if "sym_pp_stage_drw2b_hptrs" not in b:
            errs.append("R2_DRW2B_MISSING_STAGE_HPTRS: DRW2B must stage pointers via sym_pp_stage_drw2b_hptrs")
        if "herd_q4_drw2b_prep_all" not in b or "herd_q4_drw2b_attend_sub" not in b:
            errs.append("R2_DRW2B_MISSING_QSA_HOOKS: DRW2B must call herd_q4_drw2b_prep_all and herd_q4_drw2b_attend_sub")
        for ptr_field in ("at_", "r_", "xn_", "gr_inj_attn_", "q_", "qg_", "idx_q_"):
            if not re.search(rf"->{ptr_field}\s*=", b):
                errs.append(f"R2_DRW2B_MISSING_SHIFT_RESTORE_{ptr_field}: DRW2B must shift & RAII-restore e->{ptr_field}")

    # 4) Packed tiktok prof.gpu(bp::Gpu::dr, ...) coverage on BOTH DRWB and DRW2B
    packed = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok", required=False)
    if packed is None:
        errs.append("R2_SEAMS_PACKED_MISSING: musa_sym_pp_bgen_mtp_packed_tiktok not found")
    else:
        pb = packed.body
        drwb_hits = list(re.finditer(r"\bsym_pp_draft_rows_batch\s*\(", pb))
        if not drwb_hits:
            errs.append("R2_PACKED_MISSING_DRWB_FALLBACK: packed_tiktok lost sym_pp_draft_rows_batch call")
        for m in drwb_hits:
            ctx = pb[max(0, m.start() - 160) : m.start()]
            if not re.search(r"prof\.gpu\s*\(\s*bp::Gpu::dr\s*,", ctx):
                errs.append(
                    "R2_DRWB_NOT_TIMED_IN_GPU_DR: every sym_pp_draft_rows_batch call in packed_tiktok "
                    "MUST be wrapped in prof.gpu(bp::Gpu::dr, ...)!"
                )
        drw2b_hits = list(re.finditer(r"\bsym_pp_draft_rows_and_batch_fused_argmax\s*\(", pb))
        if not drw2b_hits:
            errs.append("R2_PACKED_MISSING_DRW2B_CALL: packed_tiktok does not wire sym_pp_draft_rows_and_batch_fused_argmax")
        for m in drw2b_hits:
            ctx = pb[max(0, m.start() - 180) : m.start()]
            if not re.search(r"prof\.gpu\s*\(\s*bp::Gpu::dr\s*,", ctx):
                errs.append("R2_DRW2B_NOT_TIMED_IN_GPU_DR: DRW2B call in packed_tiktok MUST be wrapped in prof.gpu(bp::Gpu::dr, ...)")

    return errs


# =============================================================================
# Section 4: R3 Live C++20 Execution of Real `musa_sym_pp_bgen_mtp_packed_tiktok`
# =============================================================================

@dataclass
class Drw2bParamBinding:
    params_decl: str
    has_hit_pos: bool
    hit_seqs_name: str
    hit_toks_name: str
    hit_pos_name: Optional[str]
    hit_n_name: str
    sub_seqs_name: str
    sub_toks_name: str
    sub_hn_offs_name: str
    sub_m_name: str
    d_dst_name: str
    h_dst_name: str
    slot_name: str
    e_name: str
    param_count: int


def parse_drw2b_signature(fn: FuncDef) -> Drw2bParamBinding:
    """Parse real parameter list of sym_pp_draft_rows_and_batch_fused_argmax without coupling to naming."""
    raw_params = split_top_level(fn.params, ",")
    names: List[str] = []
    types: List[str] = []
    for p in raw_params:
        p_no_def = p.split("=")[0].strip()
        m = re.search(r"([A-Za-z_]\w*)\s*$", p_no_def)
        if not m:
            raise AssertionError(f"Cannot parse parameter `{p}` in sym_pp_draft_rows_and_batch_fused_argmax")
        names.append(m.group(1))
        types.append(p_no_def[: m.start()].strip())

    # Standard 12-param signature:
    # (Qwen4* e, const int* hit_seqs, const int32_t* hit_toks, const int64_t* hit_pos, int hit_n,
    #  const int* sub_seqs, const int32_t* sub_toks, const int* sub_hn_offs, int sub_m,
    #  Likeliest* d_dst, Likeliest* h_dst, int drbt_slot = 0)
    # Also tolerate 11-param variant without hit_pos (computed internally from seq_pos_ref - 1)
    # or 13-param variant with trailing bool need_own = false.
    if len(names) < 11:
        raise AssertionError(f"sym_pp_draft_rows_and_batch_fused_argmax has too few params ({len(names)}): {fn.params}")

    has_hit_pos = ("int64_t" in types[3] or "long" in types[3]) and ("*" in types[3])
    if has_hit_pos:
        return Drw2bParamBinding(
            params_decl=fn.params,
            has_hit_pos=True,
            e_name=names[0],
            hit_seqs_name=names[1],
            hit_toks_name=names[2],
            hit_pos_name=names[3],
            hit_n_name=names[4],
            sub_seqs_name=names[5],
            sub_toks_name=names[6],
            sub_hn_offs_name=names[7],
            sub_m_name=names[8],
            d_dst_name=names[9],
            h_dst_name=names[10],
            slot_name=names[11] if len(names) > 11 else "drbt_slot",
            param_count=len(names),
        )
    return Drw2bParamBinding(
        params_decl=fn.params,
        has_hit_pos=False,
        e_name=names[0],
        hit_seqs_name=names[1],
        hit_toks_name=names[2],
        hit_pos_name=None,
        hit_n_name=names[3],
        sub_seqs_name=names[4],
        sub_toks_name=names[5],
        sub_hn_offs_name=names[6],
        sub_m_name=names[7],
        d_dst_name=names[8],
        h_dst_name=names[9],
        slot_name=names[10] if len(names) > 10 else "drbt_slot",
        param_count=len(names),
    )


def run_r3_packed_state_machine_live(seams_src: str, tag: str = "r3_packed_sm") -> List[str]:
    """Compile and execute the REAL musa_sym_pp_bgen_mtp_packed_tiktok across 12 Algorithm G witnesses."""
    clean = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    packed = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok", required=False)
    drw2b_fn = extract_function(clean, "sym_pp_draft_rows_and_batch_fused_argmax", required=False)
    env_fn = extract_function(clean, "musa_drw2b_enabled", required=False)
    if packed is None:
        return ["R3_PACKED_MISSING: musa_sym_pp_bgen_mtp_packed_tiktok not found"]
    if drw2b_fn is None:
        return ["R3_DRW2B_FUNC_MISSING: sym_pp_draft_rows_and_batch_fused_argmax not found"]
    if env_fn is None:
        return ["R3_DRW2B_ENV_MISSING: musa_drw2b_enabled not found"]

    b = parse_drw2b_signature(drw2b_fn)
    hit_pos_expr = f"{b.hit_pos_name}[j]" if b.has_hit_pos else f"(seq_pos_ref({b.e_name}, {b.hit_seqs_name}[j]) - 1)"
    mock_drw2b_body = f"""
static bool sym_pp_draft_rows_and_batch_fused_argmax({b.params_decl}) {{
    ++g_log.drw2b_calls;
    Drw2bRec rec{{}};
    rec.in_gpu_dr = g_log.in_gpu_dr;
    rec.hit_n = {b.hit_n_name};
    rec.sub_m = {b.sub_m_name};
    rec.slot = {b.slot_name};
    for (int j = 0; j < {b.hit_n_name} && j < 4; ++j) {{
        rec.hit_seqs[j] = {b.hit_seqs_name}[j];
        rec.hit_toks[j] = {b.hit_toks_name}[j];
        rec.hit_pos[j] = {hit_pos_expr};
        rec.hit_e1_pos_at_call[j] = seq_pos_ref({b.e_name}, {b.hit_seqs_name}[j]);
    }}
    for (int j = 0; j < {b.sub_m_name} && j < 4; ++j) {{
        rec.sub_seqs[j] = {b.sub_seqs_name}[j];
        rec.sub_toks[j] = {b.sub_toks_name}[j];
        rec.sub_hn_offs[j] = {b.sub_hn_offs_name} ? {b.sub_hn_offs_name}[j] : -1;
    }}
    g_log.drw2b_recs.push_back(rec);
    if (!g_cfg.drw2b_ret) return false;
    // Record KV commits for all hit slots!
    for (int j = 0; j < {b.hit_n_name} && j < 4; ++j) {{
        g_log.kv_commits.push_back({{rec.hit_seqs[j], rec.hit_pos[j], rec.hit_toks[j], "DRW2B", g_log.in_gpu_dr}});
    }}
    for (int j = 0; j < {b.sub_m_name}; ++j) {{
        {b.h_dst_name}[j].token = g_cfg.next_guess_tok;
    }}
    return true;
}}
"""

    cpp = f"""
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaEventDisableTiming = 2;
constexpr int cudaStreamNonBlocking = 1;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToHost = 2;
constexpr int cudaMemcpyDeviceToDevice = 3;
static const char* cudaGetErrorString(cudaError_t) {{ return "ok"; }}
static cudaError_t cudaGetDevice(int* d) {{ *d = 0; return cudaSuccess; }}
static cudaError_t cudaSetDevice(int) {{ return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {{ *e = new int(1); return cudaSuccess; }}
static cudaError_t cudaEventDestroy(cudaEvent_t e) {{ delete static_cast<int*>(e); return cudaSuccess; }}
static cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {{ *s = new int(2); return cudaSuccess; }}
static cudaError_t cudaStreamDestroy(cudaStream_t s) {{ delete static_cast<int*>(s); return cudaSuccess; }}
static cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {{ return cudaSuccess; }}
static cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) {{ return cudaSuccess; }}
static cudaError_t cudaEventSynchronize(cudaEvent_t) {{ return cudaSuccess; }}
static cudaError_t cudaStreamSynchronize(cudaStream_t) {{ return cudaSuccess; }}

struct KvCommit {{
    int seq = -1;
    int64_t pos = -1;
    int32_t tok = -1;
    std::string src;
    bool in_gpu_dr = false;
}};
struct Drw2bRec {{
    bool in_gpu_dr = false;
    int hit_n = 0;
    int sub_m = 0;
    int slot = 0;
    int hit_seqs[4]{{}};
    int32_t hit_toks[4]{{}};
    int64_t hit_pos[4]{{}};
    int64_t hit_e1_pos_at_call[4]{{}};
    int sub_seqs[4]{{}};
    int32_t sub_toks[4]{{}};
    int sub_hn_offs[4]{{}};
}};
struct DrwbRec {{
    bool in_gpu_dr = false;
    int m = 0;
    bool skip_hn_copy = false;
    int seqs[4]{{}};
    int32_t toks[4]{{}};
    int64_t pos_plus_1[4]{{}};
}};
struct DrbtRec {{
    bool in_gpu_dr = false;
    int m = 0;
    int seqs[4]{{}};
    int hn_offs[4]{{}};
    bool has_hn_offs = false;
}};

struct TestCfg {{
    bool drw2b_on = true;
    bool drw2b_ret = true;
    bool drwb_ret = true;
    bool drbt_ret = true;
    bool prep_hooks_present = true;
    int burst = 1;
    int32_t next_guess_tok = 777;
    // Per-group (g=0..1) per-slot (k=0..3) hit mask: true => pick0 == toks[1] (kept=2 hit)
    bool hit_mask[2][4] = {{}};
    bool hit_on_call3 = false;
    bool eos_on_grp0_slot1 = false;
    int32_t eos_tok = 9999;
}} g_cfg;

struct TestLog {{
    bool in_gpu_dr = false;
    int drw2b_calls = 0;
    int drwb_calls = 0;
    int drbt_calls = 0;
    int single_draft_rows_calls = 0;
    int single_draft_step_calls = 0;
    int hn_flush_d2d_calls = 0;
    int stage1_calls = 0;
    int drw2_prof_records = 0;
    int drwb_prof_records = 0;
    int drbt_prof_records = 0;
    std::vector<KvCommit> kv_commits;
    std::vector<Drw2bRec> drw2b_recs;
    std::vector<DrwbRec> drwb_recs;
    std::vector<DrbtRec> drbt_recs;
    void clear() {{
        in_gpu_dr = false;
        drw2b_calls = drwb_calls = drbt_calls = single_draft_rows_calls = single_draft_step_calls = 0;
        hn_flush_d2d_calls = stage1_calls = 0;
        drw2_prof_records = drwb_prof_records = drbt_prof_records = 0;
        kv_commits.clear();
        drw2b_recs.clear();
        drwb_recs.clear();
        drbt_recs.clear();
    }}
}} g_log;

static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t) {{
    if (kind == cudaMemcpyDeviceToDevice && dst != src && bytes == 8192u * sizeof(float)) {{
        ++g_log.hn_flush_d2d_calls;
    }}
    return cudaSuccess;
}}

namespace strata::poly {{
struct Likeliest {{ int32_t token = -1; float logit = 0.0f; }};
struct Img {{ int64_t at = 0; int n = 0; }};
struct SeqState {{
    int64_t pos = 0;
    int64_t ahead_pos = -1;
    int32_t ahead_tok = -1;
    std::vector<Img> images;
    std::vector<float> hn_mem;
    std::vector<float> state_mem;
}};
struct Opt {{
    int window = 2;
    int64_t max_context = 4096;
    bool dump = false;
    bool graphs = true;
    int kv_resident = 0;
}};
struct Engine {{
    virtual ~Engine() = default;
    int device_ = 0;
    void* st_ = nullptr;
    std::unique_ptr<Engine> next_;
    bool draft_ = false;
    bool recorded_ = false;
    int bound_ = 0;
    int64_t pos_ = 0;
    int64_t ahead_pos_ = -1;
    int32_t ahead_tok_ = -1;
    int win_ = 0;
    int rows_ = 32;
    int buf_rows_ = 8;
    int wlogits_rows_ = 16;
    int n_used_ = 8;
    int rec_n_ = 16;
    int n_embd_ = 2048;
    int n_vocab_ = 32000;
    int hc_ = 4;
    int hc_dim_ = 8192;
    float* hn_ = nullptr;
    float* state_ = nullptr;
    float* step_snap_ = nullptr;
    Likeliest* d_picks_ = nullptr;
    Likeliest* h_picks_ = nullptr;
    float* logits_ = nullptr;
    Opt opt_;
    std::vector<Img> images_;
    std::vector<SeqState> seqs_;
    struct Stats {{ long long tokens = 0; }} stats_;

    int sequences() const {{ return int(seqs_.size()); }}
    int64_t max_context() const {{ return opt_.max_context; }}
    bool batch_heads() const {{ return true; }}
    bool rows_snaps() const {{ return true; }}
    int card_rows() const {{ return 128; }}
    int draft_rows() const {{ return 16384; }}
    size_t draft_h_floats() const {{ return 8192u; }}
    void end_read() {{}}
    float embed_scale() const {{ return 1.0f; }}
    const Img* image_at(int64_t) const {{ return nullptr; }}
    void hold(int s) {{
        if (bound_ >= 0 && bound_ < int(seqs_.size())) {{
            seqs_[size_t(bound_)].pos = pos_;
            seqs_[size_t(bound_)].ahead_pos = ahead_pos_;
            seqs_[size_t(bound_)].ahead_tok = ahead_tok_;
        }}
        bound_ = s;
        pos_ = seqs_[size_t(s)].pos;
        ahead_pos_ = seqs_[size_t(s)].ahead_pos;
        ahead_tok_ = seqs_[size_t(s)].ahead_tok;
        hn_ = seqs_[size_t(s)].hn_mem.data();
        state_ = seqs_[size_t(s)].state_mem.data();
    }}
    void cover(int64_t) {{}}
    void embed(int32_t tok, float* dst) {{ dst[0] = float(tok); }}
    bool input(int32_t tok, int64_t, float* dst) {{ dst[0] = float(tok); return true; }}
    float* seq_state(int s, const float* base) {{
        if (base == hn_) return seqs_[size_t(s)].hn_mem.data();
        return seqs_[size_t(s)].state_mem.data();
    }}
    void on_keep_truncate(int64_t, int, int) {{}}
    void on_keep(int64_t, int) {{}}
    void on_after_keep(int64_t) {{}}
    void draft_rows(const int32_t* toks, int first, int kept) {{
        if (first == 1 && kept == 2) ++g_log.single_draft_rows_calls;
        for (int i = first; i < kept; ++i) {{
            g_log.kv_commits.push_back({{bound_, pos_ + i, toks[i], "single_draft_rows", g_log.in_gpu_dr}});
        }}
    }}
    void draft_step(int32_t, int) {{ ++g_log.single_draft_step_calls; }}
}};
struct Qwen4 : Engine {{
    bool df2_ = false;
    bool basinkv_on() const {{ return false; }}
}};
static void likeliest(const float*, int, Likeliest* dst, void*) {{ dst->token = g_cfg.next_guess_tok; }}
}} // namespace strata::poly

using strata::poly::Engine;
using strata::poly::Qwen4;
using strata::poly::Likeliest;

struct SymSamplingLayout {{
    float temperature = 0.0f;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
}};
struct SymSlotLayout {{
    bool active = true, stop = false;
    int32_t next = 100;
    long long produced = 0, max_new = 10;
    SymSamplingLayout sampling{{}};
    std::mt19937_64 rng;
    std::vector<int32_t> held;
    std::vector<float> first;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
}};
struct PackedRow0Preload {{
    int m = 0;
    int32_t toks[4]{{}};
    long long pos[4]{{}};
    float* buf = nullptr;
    size_t e_row = 0;
    bool valid = false;
}};

static int64_t& seq_pos_ref(Engine* e, int s) {{
    return (s == e->bound_) ? e->pos_ : e->seqs_[size_t(s)].pos;
}}
static int64_t& seq_ahead_pos_ref(Engine* e, int s) {{
    return (s == e->bound_) ? e->ahead_pos_ : e->seqs_[size_t(s)].ahead_pos;
}}
static int32_t& seq_ahead_tok_ref(Engine* e, int s) {{
    return (s == e->bound_) ? e->ahead_tok_ : e->seqs_[size_t(s)].ahead_tok;
}}
static const std::vector<strata::poly::Img>& seq_images_ref(const Engine* e, int s) {{
    return (s == e->bound_) ? e->images_ : e->seqs_[size_t(s)].images;
}}
static bool seq_image_at(const Engine*, int, int64_t) {{ return false; }}
static float* seq_state_ptr(Engine* e, int s) {{ return e->seqs_[size_t(s)].state_mem.data(); }}

namespace gm {{
namespace bgen_prof {{
enum class Host {{ wait_st1, emit_keep, wait_dr, st0_enq }};
enum class Gpu {{ st1, dr, st0 }};
enum class Draft {{ drwb, drbt, drw2, fallback }};
static int level() {{ return 2; }}
static bool trace_enabled() {{ return false; }}
struct BgenBurstProfile {{
    struct Scope {{ ~Scope() = default; }};
    BgenBurstProfile(const char*, int, int, bool) {{}}
    void init_gpu(cudaStream_t, cudaStream_t, int) {{}}
    bool tracing() const {{ return false; }}
    Scope steady_beat() {{ return {{}}; }}
    Scope time(Host) {{ return {{}}; }}
    template <class Fn>
    auto host(Host, Fn&& fn) {{ return fn(); }}
    template <class Fn>
    bool gpu(Gpu phase, Fn&& fn) {{
        bool prev = g_log.in_gpu_dr;
        if (phase == Gpu::dr) g_log.in_gpu_dr = true;
        bool r = fn();
        g_log.in_gpu_dr = prev;
        return r;
    }}
    void verification_complete(bool, int) {{}}
    void record_window(int, int) {{}}
    void record_beat() {{}}
    void record_draft(Draft d) {{
        if (d == Draft::drw2) ++g_log.drw2_prof_records;
        if (d == Draft::drwb) ++g_log.drwb_prof_records;
        if (d == Draft::drbt) ++g_log.drbt_prof_records;
    }}
    void trace_event(const char*, int = 0) {{}}
    void trace_stage1(int, int, const int*, int, uint64_t) {{}}
    void emit_summary() {{}}
}};
}} // namespace bgen_prof
static Likeliest g_ded_d[8], g_ded_h[8];
static bool sym_pp_draft_picks_buf(void** d, void** h, int* cap) {{
    *d = g_ded_d; *h = g_ded_h; *cap = 8; return true;
}}
static void* imma_lookup_decode_scratch(Engine*, size_t* b) {{
    static uint8_t scr[64];
    *b = sizeof(scr);
    return scr;
}}
static bool likeliest_rows_musa(const float*, int, int m, Likeliest* d, void*, size_t, void*) {{
    for (int i = 0; i < m; ++i) d[i].token = g_cfg.next_guess_tok;
    return true;
}}
}} // namespace gm
using gm::imma_lookup_decode_scratch;
using gm::likeliest_rows_musa;
static size_t imma_work_scratch_bytes(size_t b) {{ return b; }}

struct SymPpTel {{ std::atomic<uint64_t> graph_hit[2]; }};
static SymPpTel& sym_pp_tel() {{ static SymPpTel t; return t; }}
static std::mutex& sym_batch_mtp_mu() {{ static std::mutex m; return m; }}
static std::unordered_map<const void*, int>& sym_batch_mtp_map() {{
    static std::unordered_map<const void*, int> mp; return mp;
}}
static bool musa_batch_mtp_enabled() {{ return true; }}
static bool sym_ep2_is_ready() {{ return false; }}
static int sym_tiktok_burst() {{ return g_cfg.burst; }}
static bool sym_pp_can_take_pair(const Engine*, int) {{ return true; }}
static void (*herd_q4_hot_tail_prepare_batch)(void*, const int*, int) = nullptr;

static bool stub_prep_all(void*, int, int, int, bool*) noexcept {{ return true; }}
static void stub_attend_sub(void*, int, int, bool) {{}}
static bool (*herd_q4_drw2b_prep_all)(void*, int, int, int, bool*) noexcept = stub_prep_all;
static void (*herd_q4_drw2b_attend_sub)(void*, int, int, bool) = stub_attend_sub;

static bool musa_drw2b_enabled() noexcept {{ return g_cfg.drw2b_on; }}
static bool musa_gdn_dparity_pp_enabled() noexcept {{ return false; }}
static bool musa_leapquant_dparity_ready() noexcept {{ return false; }}

static bool sym_pp_packed_mtp_stage0(Engine*, const int*, const int32_t* const*, const int*,
                                     float* const*, int, int, int, const PackedRow0Preload* = nullptr,
                                     const uint8_t* = nullptr) {{
    return true;
}}
static bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* const* toks,
                                     const int* wlens, float* const*, int m, int,
                                     const uint8_t* = nullptr) {{
    const int g = g_log.stage1_calls % 2;
    ++g_log.stage1_calls;
    int off = 0;
    for (int k = 0; k < m; ++k) {{
        const bool want_hit = g_cfg.hit_mask[g][k] && wlens[k] == 2;
        if (g == 0 && k == 1 && g_cfg.eos_on_grp0_slot1) {{
            e1->h_picks_[off].token = g_cfg.eos_tok;
        }} else if (want_hit) {{
            e1->h_picks_[off].token = toks[k][1];
            e1->h_picks_[off + 1].token = 500 + g * 10 + k;
        }} else {{
            e1->h_picks_[off].token = 300 + g * 10 + k;
            if (wlens[k] == 2) e1->h_picks_[off + 1].token = 399;
        }}
        off += wlens[k];
    }}
    return true;
}}

static bool sym_pp_draft_rows_batch(Qwen4* e, const int* seqs, const int32_t* toks_at_1, int m,
                                    bool skip_hn_copy = false) {{
    ++g_log.drwb_calls;
    DrwbRec rec{{}};
    rec.in_gpu_dr = g_log.in_gpu_dr;
    rec.m = m;
    rec.skip_hn_copy = skip_hn_copy;
    for (int k = 0; k < m && k < 4; ++k) {{
        rec.seqs[k] = seqs[k];
        rec.toks[k] = toks_at_1[k];
        // Real DRWB computes p1 = seq_pos_ref(e, sk) + 1!
        rec.pos_plus_1[k] = seq_pos_ref(e, seqs[k]) + 1;
    }}
    g_log.drwb_recs.push_back(rec);
    if (!g_cfg.drwb_ret) return false;
    for (int k = 0; k < m && k < 4; ++k) {{
        g_log.kv_commits.push_back({{seqs[k], rec.pos_plus_1[k], toks_at_1[k], "DRWB", g_log.in_gpu_dr}});
    }}
    return true;
}}

static bool sym_pp_draft_batch_fused_argmax(Qwen4*, const int* seqs, const int32_t*, int m,
                                            Likeliest*, Likeliest* h_dst, int = 0,
                                            bool = false, const int* hn_offs = nullptr) {{
    ++g_log.drbt_calls;
    DrbtRec rec{{}};
    rec.in_gpu_dr = g_log.in_gpu_dr;
    rec.m = m;
    rec.has_hn_offs = (hn_offs != nullptr);
    for (int k = 0; k < m && k < 4; ++k) {{
        rec.seqs[k] = seqs[k];
        rec.hn_offs[k] = hn_offs ? hn_offs[k] : 0;
    }}
    g_log.drbt_recs.push_back(rec);
    if (!g_cfg.drbt_ret) return false;
    for (int k = 0; k < m; ++k) h_dst[k].token = g_cfg.next_guess_tok;
    return true;
}}

static bool sym_pp_draft_step_fused_argmax(Qwen4*, int32_t, int, Likeliest*, Likeliest* h_dst,
                                           int, int, int, bool = false) {{
    ++g_log.single_draft_step_calls;
    h_dst->token = g_cfg.next_guess_tok;
    return true;
}}

{mock_drw2b_body}

{packed.full}

static bool is_eos_cb(const void*, int32_t tok) {{ return tok == g_cfg.eos_tok; }}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ std::fprintf(stderr, "FAIL [%s]: %s\\n", case_name, msg); return 1; }} }} while (0)

struct CaseSpec {{
    const char* name;
    int N;
    bool drw2b_on;
    bool drw2b_ret;
    bool drwb_ret;
    bool hit_g0[4];
    int max_new_g0[4];
    bool eos_g0_s1;
    int64_t max_ctx;
    int burst;
    bool hit_on_call3;
    int exp_drw2b_calls;
    int exp_drwb_calls;
    int exp_single_draft_rows;
    int exp_hit_n;
    int exp_sub_m;
    int exp_sub_hn_offs[4];
    bool check_drw2b_hn_offs;
    int min_hn_flushes;
}};

static int run_steady_case(const CaseSpec& cs) {{
    const char* case_name = cs.name;
    g_log.clear();
    g_cfg = TestCfg{{}};
    g_cfg.drw2b_on = cs.drw2b_on;
    g_cfg.drw2b_ret = cs.drw2b_ret;
    g_cfg.drwb_ret = cs.drwb_ret;
    g_cfg.burst = cs.burst;
    g_cfg.hit_on_call3 = cs.hit_on_call3;
    g_cfg.eos_on_grp0_slot1 = cs.eos_g0_s1;
    for (int k = 0; k < 4; ++k) g_cfg.hit_mask[0][k] = cs.hit_g0[k];

    Qwen4 e0;
    auto e1_u = std::make_unique<Qwen4>();
    Qwen4* e1 = e1_u.get();
    e0.device_ = 0; e1->device_ = 1;
    e0.draft_ = false; e1->draft_ = true;
    e0.opt_.max_context = cs.max_ctx;
    e1->opt_.max_context = cs.max_ctx;
    int st0_i = 10, st1_i = 11;
    e0.st_ = &st0_i; e1->st_ = &st1_i;
    std::vector<float> snap0(size_t(cs.N + 2) * 16u, 0.0f);
    std::vector<float> snap1(size_t(cs.N + 2) * 16u, 0.0f);
    e0.step_snap_ = snap0.data();
    e1->step_snap_ = snap1.data();
    Likeliest dp[16]{{}}, hp[16]{{}};
    e1->d_picks_ = dp;
    e1->h_picks_ = hp;
    e0.seqs_.resize(size_t(cs.N + 2));
    e1->seqs_.resize(size_t(cs.N + 2));
    const int half = cs.N / 2;
    std::vector<int64_t> init_pos(size_t(cs.N + 2), 0);
    for (int s = 0; s < cs.N + 2; ++s) {{
        int64_t p = (cs.max_ctx < 200 && s > half) ? (100 + (s - half) * 3) : (100 + s * 17);
        init_pos[size_t(s)] = p;
        e0.seqs_[size_t(s)].pos = p;
        e1->seqs_[size_t(s)].pos = p;
        e0.seqs_[size_t(s)].hn_mem.resize(3u * 8192u, 0.0f);
        e1->seqs_[size_t(s)].hn_mem.resize(3u * 8192u, 0.0f);
        e0.seqs_[size_t(s)].state_mem.resize(16u, 0.0f);
        e1->seqs_[size_t(s)].state_mem.resize(16u, 0.0f);
    }}
    e0.hold(0);
    e1->hold(0);
    e0.next_ = std::move(e1_u);

    std::vector<SymSlotLayout> slots(size_t(cs.N));
    std::vector<int> active_b;
    for (int i = 0; i < cs.N; ++i) {{
        active_b.push_back(i);
        slots[size_t(i)].active = true;
        slots[size_t(i)].stop = false;
        slots[size_t(i)].next = 1000 + i;
        slots[size_t(i)].produced = 0;
        slots[size_t(i)].max_new = (i < half) ? cs.max_new_g0[i] : 20;
    }}

    const bool ok = musa_sym_pp_bgen_mtp_packed_tiktok(e0, nullptr, slots.data(), active_b, is_eos_cb);
    CHECK(ok, "packed_tiktok returned false");

    // 1) Position synchronization invariant between GPU0 and GPU1 across ALL sequences
    for (int i = 0; i < cs.N; ++i) {{
        const int s = i + 1;
        CHECK(seq_pos_ref(&e0, s) == seq_pos_ref(e1, s), "GPU0/GPU1 seq pos desynced on exit!");
    }}

    // 2) Verify EVERY DRW2B & DRWB call was wrapped inside prof.gpu(bp::Gpu::dr, ...)
    for (const auto& r : g_log.drw2b_recs) {{
        CHECK(r.in_gpu_dr, "DRW2B call NOT wrapped inside prof.gpu(bp::Gpu::dr, ...)!");
    }}
    for (const auto& r : g_log.drwb_recs) {{
        CHECK(r.in_gpu_dr, "DRWB call NOT wrapped inside prof.gpu(bp::Gpu::dr, ...)!");
    }}

    // 3) Check hit KV commits: every beat-0 hit slot MUST have EXACTLY ONE KV commit at init_pos[s] + 1!
    for (int k = 0; k < half; ++k) {{
        const int s = k + 1;
        const int64_t exp_p1 = init_pos[size_t(s)] + 1;
        const int64_t exp_p3 = init_pos[size_t(s)] + 3;
        int cnt_at_p1 = 0, cnt_at_p3 = 0, cnt_at_wrong_pos = 0;
        for (const auto& kc : g_log.kv_commits) {{
            if (kc.seq != s) continue;
            if (kc.pos == exp_p1) {{
                ++cnt_at_p1;
                CHECK(kc.tok == g_cfg.next_guess_tok, "hit KV committed wrong token (must be toks[1])");
            }} else if (cs.hit_on_call3 && kc.pos == exp_p3) {{
                ++cnt_at_p3;
                CHECK(kc.tok == g_cfg.next_guess_tok, "beat-2 hit KV committed wrong token");
            }} else if (kc.pos == exp_p1 + 2 || kc.pos == exp_p1 - 1) {{
                ++cnt_at_wrong_pos;
            }}
        }}
        if (cs.hit_g0[k]) {{
            CHECK(cnt_at_p1 == 1, "LOST OR DUPLICATE HIT KV: expected exactly 1 commit at pos_old + 1!");
            if (!cs.hit_on_call3) {{
                CHECK(cnt_at_wrong_pos == 0, "POS SHIFT BUG: hit KV committed at wrong position (e.g. new_pos+1 instead of pos_old+1)!");
            }} else {{
                CHECK(cnt_at_p3 == 1, "MULTI-BEAT HIT KV LOST OR DUPLICATE at init_pos + 3!");
            }}
        }} else {{
            CHECK(cnt_at_p1 == 0, "SPURIOUS HIT KV: miss slot must not commit hit KV at pos_old + 1");
        }}
    }}

    // 4) Check exact call counts and deferred hn_ flush count
    CHECK(g_log.drw2b_calls == cs.exp_drw2b_calls, "drw2b_calls mismatch");
    CHECK(g_log.drwb_calls == cs.exp_drwb_calls, "drwb_calls mismatch");
    CHECK(g_log.single_draft_rows_calls == cs.exp_single_draft_rows, "single_draft_rows_calls mismatch");
    CHECK(g_log.hn_flush_d2d_calls >= cs.min_hn_flushes, "missing flush_slot_hn_off D2D for non_sub/exiting slot!");

    // 5) Check DRW2B payload details when called
    if (cs.check_drw2b_hn_offs && !g_log.drw2b_recs.empty()) {{
        const auto& r = g_log.drw2b_recs[0];
        CHECK(r.hit_n == cs.exp_hit_n, "DRW2B hit_n mismatch");
        CHECK(r.sub_m == cs.exp_sub_m, "DRW2B sub_m mismatch");
        for (int k = 0; k < cs.exp_sub_m; ++k) {{
            CHECK(r.sub_hn_offs[k] == cs.exp_sub_hn_offs[k], "DRW2B sub_hn_offs mismatch (hit=2, miss=1)");
        }}
    }}
    return 0;
}}

int main() {{ return 0; }}
"""
    # Trigger grp 0 hits on stage1_call 1 (beat 0), and optionally call 3 (beat 2) for multi-beat witness!
    cpp = cpp.replace(
        "const bool want_hit = g_cfg.hit_mask[g][k] && wlens[k] == 2;",
        "const bool want_hit = ((g_log.stage1_calls == 1) || (g_cfg.hit_on_call3 && g_log.stage1_calls == 3)) && g_cfg.hit_mask[0][k] && wlens[k] == 2;",
    )
    cpp = cpp.replace(
        "if (g == 0 && k == 1 && g_cfg.eos_on_grp0_slot1) {",
        "if (g_log.stage1_calls == 1 && k == 1 && g_cfg.eos_on_grp0_slot1) {",
    )

    main_cases = """
int main() {
    const CaseSpec cases[] = {
        // 1) B=4, both hit, DRW2B ON & succeeds -> 1 DRW2B, 0 DRWB, 0 single draft_rows, hn_offs={2,2}
        {"b4_drw2b_hit2_ok", 4, true, true, true, {true, true, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 0, 0, 2, 2, {2, 2, 0, 0}, true, 0},
        // 2) B=4, asymmetric hit (slot 0 hit, slot 1 miss) -> 1 DRW2B, hn_offs={2,1}
        {"b4_drw2b_hit1_asym0_ok", 4, true, true, true, {true, false, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 0, 0, 1, 2, {2, 1, 0, 0}, true, 0},
        // 3) B=4, asymmetric hit (slot 0 miss, slot 1 hit) -> 1 DRW2B, hn_offs={1,2}
        {"b4_drw2b_hit1_asym1_ok", 4, true, true, true, {false, true, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 0, 0, 1, 2, {1, 2, 0, 0}, true, 0},
        // 4) B=4, all miss (hit_n=0) -> 0 DRW2B, 0 DRWB
        {"b4_drw2b_hit0_all_miss", 4, true, true, true, {false, false, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         0, 0, 0, 0, 2, {1, 1, 0, 0}, false, 0},
        // 5) B=4, hit_n=2, DRW2B FAILS -> MUST fallback to DRWB (exact pos_old+1!) + DRBT
        {"b4_drw2b_fail_fallback_drwb_ok", 4, true, false, true, {true, true, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 1, 0, 2, 2, {2, 2, 0, 0}, true, 0},
        // 6) B=4, hit_n=2, DRW2B FAILS AND DRWB FAILS -> MUST fallback to 2x single draft_rows at pos_old+1!
        {"b4_drw2b_fail_fallback_drwb_fail_single", 4, true, false, false, {true, true, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 1, 2, 2, 2, {2, 2, 0, 0}, true, 0},
        // 7) B=4, HERD_MUSA_DRW2B=0 -> 0 DRW2B, 1 DRWB (wrapped in gpu_dr!), 1 DRBT
        {"b4_drw2b_off_env0", 4, false, true, true, {true, true, false, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         0, 1, 0, 2, 2, {2, 2, 0, 0}, false, 0},
        // 8) B=4, hit_n=2, slot 1 max_new=3 -> can_guess_next=false -> sub_m=1 < 2 -> flushes pending DRWB!
        {"b4_sub_m1_partial_stop_flushes_drwb", 4, true, true, true, {true, true, false, false}, {20, 3, 20, 20}, false, 4096, 2, false,
         0, 1, 0, 2, 1, {0, 0, 0, 0}, false, 0},
        // 9) B=4, hit_n=1 (slot 0 hit), slot 1 hits EOS -> cur_can_continue=false -> commits hit 0 via DRWB!
        {"b4_cur_cannot_continue_eos_flushes_drwb", 4, true, true, true, {true, false, false, false}, {20, 20, 20, 20}, true, 4096, 2, false,
         0, 1, 0, 1, 1, {0, 0, 0, 0}, false, 0},
        // 10) B=8, all 4 hit -> 1 DRW2B (tot_m=8), 0 DRWB, hn_offs={2,2,2,2}
        {"b8_drw2b_hit4_sub4_ok", 8, true, true, true, {true, true, true, true}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 0, 0, 4, 4, {2, 2, 2, 2}, true, 0},
        // 11) B=8, 2 hit (slots 0,2) + 2 miss (slots 1,3) -> 1 DRW2B (tot_m=6), hn_offs={2,1,2,1}
        {"b8_drw2b_hit2_mixed_sub4_ok", 8, true, true, true, {true, false, true, false}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 0, 0, 2, 4, {2, 1, 2, 1}, true, 0},
        // 12) B=8, 3 hit, DRW2B FAILS -> fallback DRWB commits all 3 at exact pos_old+1!
        {"b8_drw2b_fail_fallback_pos_exact", 8, true, false, true, {true, true, false, true}, {20, 20, 20, 20}, false, 4096, 2, false,
         1, 1, 0, 3, 4, {2, 2, 1, 2}, true, 0},
        // 13) B=4, max_ctx=136: s=1(117) miss, s=2(134) hit -> keep_group_gpu1 defers pending_drwb & hn_off,
        //     then s=2 pos becomes 136 (pos+1=137 > 136) flipping cur_can_continue: true -> false!
        //     MUST flush pending DRWB at exact pos_old+1 (135) AND flush slot 0 hn_off D2D!
        {"b4_max_ctx_flips_cur_can_continue_flushes_drwb", 4, true, true, true, {false, true, false, false}, {20, 20, 20, 20}, false, 136, 2, false,
         0, 1, 0, 1, 2, {0, 0, 0, 0}, false, 1},
        // 14) B=8, slots 0,1,2 hit (hit_n=3), slot 2 max_new=3 -> non_sub_idxs={2}, sub_m=3 (slots 0,1,3) -> tot_m=6 DRW2B + slot 2 hn_off flush!
        {"b8_hit3_sub3_non_sub_hit_flushes_hn_off", 8, true, true, true, {true, true, true, false}, {20, 20, 3, 20}, false, 4096, 2, false,
         1, 0, 0, 3, 3, {2, 2, 1, 0}, true, 1},
        // 15) B=4, burst=3, two consecutive grp0 hits (beat 0 & beat 2) -> 2 DRW2B calls, commits at init_pos+1 AND init_pos+3!
        {"b4_drw2b_multi_beat_two_consecutive_grp0_hits", 4, true, true, true, {true, true, false, false}, {20, 20, 20, 20}, false, 4096, 3, true,
         2, 0, 0, 2, 2, {2, 2, 0, 0}, true, 0},
    };
    int count = 0;
    for (const auto& cs : cases) {
        if (run_steady_case(cs) != 0) return 1;
        ++count;
    }
    std::printf("PACKED_DRW2B_SM_ALL_OK count=%d\\n", count);
    return 0;
}
"""
    cpp = cpp[: cpp.rfind("int main()")] + main_cases

    try:
        bin_path = compile_cpp20(cpp, tag)
    except AssertionError as exc:
        return [f"R3_PACKED_COMPILE_FAIL: {exc}"]

    res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    if res.returncode != 0 or "PACKED_DRW2B_SM_ALL_OK count=15" not in res.stdout:
        return [
            f"R3_PACKED_LIVE_FAIL: rc={res.returncode}\nSTDOUT:\n{res.stdout.strip()}\nSTDERR:\n{res.stderr.strip()}"
        ]
    return []


# =============================================================================
# Section 5: R4 Live C++20 Execution of Real `sym_pp_draft_rows_and_batch_fused_argmax`
# =============================================================================

def run_r4_drw2b_live_layout_wkey_raii(seams_src: str, tag: str = "r4_drw2b_live") -> List[str]:
    """Compile and execute the REAL sym_pp_draft_rows_and_batch_fused_argmax across 15+12 witnesses."""
    clean = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    drw2b_fn = extract_function(clean, "sym_pp_draft_rows_and_batch_fused_argmax", required=False)
    if drw2b_fn is None:
        return ["R4_DRW2B_FUNC_MISSING: sym_pp_draft_rows_and_batch_fused_argmax not found"]

    b = parse_drw2b_signature(drw2b_fn)
    if b.has_hit_pos:
        call_expr = (
            "sym_pp_draft_rows_and_batch_fused_argmax(&e, hit_seqs, hit_toks, hit_pos, hit_n, "
            "sub_seqs, sub_toks, sub_hn_offs, sub_m, d_dst, h_dst, slot)"
        )
    else:
        call_expr = (
            "sym_pp_draft_rows_and_batch_fused_argmax(&e, hit_seqs, hit_toks, hit_n, "
            "sub_seqs, sub_toks, sub_hn_offs, sub_m, d_dst, h_dst, slot)"
        )

    cpp = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorInvalidValue = 1;
constexpr int cudaHostAllocDefault = 0;
constexpr int cudaEventDisableTiming = 2;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToHost = 2;
constexpr int cudaMemcpyDeviceToDevice = 3;

struct MockEnv {{
    bool drw2b_on = true;
    bool prep_ret = true;
    bool prep_sparse_out = false;
    bool eh_compact_ret = true;
    bool fail_event_record = false;
    bool throw_in_attend = false;
    bool throw_in_gr_ffn = false;
    bool throw_in_moe = false;
    bool use_null_prep = false;
    bool use_null_attend = false;
    bool has_u8_dproj = true;
    bool has_u3_out = true;
    bool has_lds = true;
    bool allow_graph_env = true;
    int event_record_calls = 0;
    int event_sync_calls = 0;
    int eh_fp32_calls = 0;
    int eh_fp32_max_m = 0;
}} g_env;

static cudaError_t cudaGetDevice(int* d) {{ *d = 1; return cudaSuccess; }}
static cudaError_t cudaSetDevice(int) {{ return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {{ *e = new int(1); return cudaSuccess; }}
static cudaError_t cudaEventDestroy(cudaEvent_t e) {{ delete static_cast<int*>(e); return cudaSuccess; }}
static cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {{
    ++g_env.event_record_calls;
    return g_env.fail_event_record ? cudaErrorInvalidValue : cudaSuccess;
}}
static cudaError_t cudaEventSynchronize(cudaEvent_t) {{
    ++g_env.event_sync_calls;
    return cudaSuccess;
}}
template <typename T>
static cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned) {{
    *p = static_cast<T*>(std::calloc(1, bytes));
    return *p ? cudaSuccess : cudaErrorInvalidValue;
}}
static cudaError_t cudaFreeHost(void* p) {{ std::free(p); return cudaSuccess; }}

namespace strata::poly {{
struct Likeliest {{ int32_t token = -1; float logit = 0.0f; }};
struct Dev {{ void* p = nullptr; int type = 0; int n_in = 0; int n_out = 0; float scale = 1.0f; }};
struct Layer {{ bool moe = true; }};
struct Block {{ bool gdn = false; int idx_block = 4; Dev hc_attn; Dev hc_ffn; }};
struct Img {{ int64_t at = 0; int n = 0; }};
struct SeqState {{
    int64_t pos = 0;
    int64_t kv_rows = 4096;
    int64_t kv_reach = 0;
    bool kv_empty = false;
    std::vector<Img> images;
    std::vector<float> hn_mem;
}};
struct Opt {{
    int window = 2;
    int64_t max_context = 4096;
    bool dump = false;
    bool graphs = true;
    int kv_resident = 0;
}};
struct Engine {{
    struct Row {{ int seq; int64_t pos; float* snap; }};
    int device_ = 1;
    void* st_ = nullptr;
    int bound_ = 0;
    int64_t pos_ = 0;
    int n_layer_ = 40;
    int n_vocab_ = 32000;
    int n_embd_ = 2048;
    int n_head_ = 16;
    int n_kv_ = 2;
    int head_dim_ = 256;
    int idx_heads_ = 4;
    int idx_dim_ = 128;
    int hc_ = 4;
    int hc_dim_ = 8192;
    int rows_ = 32;
    int buf_rows_ = 8;
    int n_used_ = 8;
    float rms_eps_ = 1e-6f;
    bool block_layer_ = true;
    bool recording_ = false;
    bool whole_rec_ = false;
    bool prompt_scratch_ = false;
    bool prompt_lent_ = false;
    bool work_lent_ = false;
    bool bell_ = false;
    bool card_far_ = false;
    bool df2_ = false;
    bool moe_left_ = false;
    float* moe_left_scale_ = nullptr;
    float* tok_ = nullptr;
    const Row* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    float* cur_ = nullptr;
    float* h_r_ = nullptr;
    long long* at_ = nullptr;
    float* r_ = nullptr;
    float* xn_ = nullptr;
    void* xq_ = nullptr;
    float* gr_xn_ = nullptr;
    float* gr_inj_attn_ = nullptr;
    float* gr_inj_ffn_ = nullptr;
    float* ao_ = nullptr;
    float* q_ = nullptr;
    float* qg_ = nullptr;
    float* idx_q_ = nullptr;
    float* hn_ = nullptr;
    float* logits_ = nullptr;
    void* ev_hr_ = nullptr;
    Dev d_enorm_, d_hnorm_, d_proj_, d_hc_head_, output_;
    Opt opt_;
    std::vector<Img> images_;
    std::vector<SeqState> seqs_;
    std::vector<Layer> layers_;
    std::vector<Block> blocks_;
    bool basinkv_flag_ = false;
    int kv_ring_val_ = 0;
    bool all_cached_flag_ = true;

    int sequences() const {{ return int(seqs_.size()); }}
    bool all_cached() const {{ return all_cached_flag_; }}
    bool basinkv_on() const {{ return basinkv_flag_; }}
    int kv_ring() const {{ return kv_ring_val_; }}
    int card_rows() const {{ return 128; }}
    int draft_rows() const {{ return 16384; }}
    bool can_record(int) const {{ return true; }}
    int64_t room(int) const {{ return 2048; }}
    int64_t turn(int64_t p) const {{ return p; }}
    const Img* image_at(int64_t) const {{ return nullptr; }}
    void hold(int s) {{
        bound_ = s;
        pos_ = seqs_[size_t(s)].pos;
        hn_ = seqs_[size_t(s)].hn_mem.data();
    }}
    void cover(int64_t) {{}}
    void embed(int32_t tok, float* dst) {{
        for (int i = 0; i < n_embd_; ++i) dst[i] = float(tok) + float(i) * 0.001f;
    }}
    void input(int32_t tok, int64_t, float* dst) {{ embed(tok, dst); }}
    float* seq_state(int s, const float*) {{ return seqs_[size_t(s)].hn_mem.data(); }}
    void gr_read(const Dev& d, float*, float*, void*, float*, int m);
    void gr_read_after_write(const Dev&, float*, float*, float*, float*, void*, float*, int m);
    void moe_router(Layer&, int m);
    void moe_shared(Layer&, int, int m);
    bool moe_card(Layer&, int, int m, bool, int, int, bool);
    bool moe(Layer&, int, int) {{ return false; }}
    void moe_add(int) {{}}
    void layer_tail(Layer&, int, int m);
    void lin(const Dev&, const float*, float*, int, void* = nullptr);
    void finish_logits(float*, int) {{}}
}};
struct Qwen4 : Engine {{}};
static void likeliest(const float*, int, Likeliest*, void*) {{}}
}} // namespace strata::poly

using strata::poly::Engine;
using strata::poly::Qwen4;
using strata::poly::Likeliest;
using strata::poly::Dev;
using strata::poly::Layer;
using strata::poly::Block;

struct Trace {{
    int h2d_cur_calls = 0;
    size_t h2d_cur_bytes = 0;
    std::vector<float> cur_row0_vals;
    int h2d_at_calls = 0;
    std::vector<long long> at_vals;
    int d2h_dst_calls = 0;
    size_t d2h_dst_bytes = 0;
    int stage_hptrs_calls = 0;
    int stage_hptrs_slot = -1;
    int stage_hptrs_cnt = 0;
    const float* staged_ptrs[8] = {{}};
    int exec_graph_calls = 0;
    std::vector<int> last_wkey;
    std::vector<std::string> ops;
    // Observed pointer state inside prep_all and attend_sub
    int prep_hit_n = -1, prep_sub_m = -1, prep_n_rows_of = -1;
    std::vector<Engine::Row> prep_rows;
    int attend_sub_m = -1, attend_n_rows_of = -1;
    bool attend_any_sparse = false;
    const Engine::Row* attend_rows_ptr = nullptr;
    ptrdiff_t attend_at_off = -999, attend_r_off = -999, attend_xn_off = -999;
    ptrdiff_t attend_inj_off = -999, attend_q_off = -999, attend_qg_off = -999, attend_idxq_off = -999;
    bool moe_defer_head_seen = false;
    bool rows_of_cleared_before_ffn = false;
    int dproj_preq_rows = -1;
    int lmhead_rows = -1;
    void clear() {{ *this = Trace{{}}; }}
}} g_tr;

struct BasePtrs {{
    long long* at = nullptr;
    float* r = nullptr;
    float* xn = nullptr;
    float* inj = nullptr;
    float* q = nullptr;
    float* qg = nullptr;
    float* idx_q = nullptr;
    Engine::Row* rows_base = nullptr;
}} g_base;

static float* g_cur_addr = nullptr;
static long long* g_at_addr = nullptr;
static Likeliest* g_h_dst_addr = nullptr;

static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t) {{
    if (kind == cudaMemcpyHostToDevice && dst == g_cur_addr) {{
        ++g_tr.h2d_cur_calls;
        g_tr.h2d_cur_bytes = bytes;
        size_t n_rows = bytes / (2048u * sizeof(float));
        g_tr.cur_row0_vals.resize(n_rows);
        const float* sf = static_cast<const float*>(src);
        for (size_t r = 0; r < n_rows; ++r) g_tr.cur_row0_vals[r] = sf[r * 2048u];
        std::memcpy(dst, src, bytes);
    }} else if (kind == cudaMemcpyHostToDevice && dst == g_at_addr) {{
        ++g_tr.h2d_at_calls;
        size_t cnt = bytes / sizeof(long long);
        g_tr.at_vals.assign(static_cast<const long long*>(src), static_cast<const long long*>(src) + cnt);
        std::memcpy(dst, src, bytes);
    }} else if (kind == cudaMemcpyDeviceToHost && dst == g_h_dst_addr) {{
        ++g_tr.d2h_dst_calls;
        g_tr.d2h_dst_bytes = bytes;
        g_tr.ops.push_back("d2h_picks");
    }}
    return cudaSuccess;
}}

static bool g_allow_defer_moe_combine = false;
static int g_moe_xn_cache = 0;
static int g_deferred_shared = 0;
struct DeferMoeCombineGuard {{
    bool prev;
    DeferMoeCombineGuard() : prev(g_allow_defer_moe_combine) {{}}
    ~DeferMoeCombineGuard() {{ g_allow_defer_moe_combine = prev; }}
}};
static void flush_pending_moe_combine() {{}}
static void invalidate_attn_xn_cache() {{}}
static bool musa_drw2b_enabled() noexcept {{ return g_env.drw2b_on; }}
static bool musa_draft_graph_enabled() noexcept {{ return g_env.allow_graph_env; }}
static bool musa_draft_rows_graph_enabled() noexcept {{ return g_env.allow_graph_env; }}
static bool musa_lmhead_fused_argmax_enabled() noexcept {{ return true; }}
static bool musa_q4_draft_index_needs_axes(const Qwen4*, int64_t) noexcept {{ return false; }}
static const void* const* musa_layer_slots(Engine*, int) noexcept {{
    static const void* dummy[1] = {{reinterpret_cast<const void*>(1)}};
    return dummy;
}}
static size_t imma_work_scratch_bytes(size_t b) {{ return b; }}

static int64_t& seq_pos_ref(Engine* e, int s) {{ return (s == e->bound_) ? e->pos_ : e->seqs_[size_t(s)].pos; }}
static int64_t seq_kv_rows_val(const Engine* e, int s) {{ return e->seqs_[size_t(s)].kv_rows; }}
static bool seq_kv_empty(const Engine* e, int s) {{ return e->seqs_[size_t(s)].kv_empty; }}
static int64_t& seq_kv_reach_ref(Engine* e, int s) {{ return e->seqs_[size_t(s)].kv_reach; }}
static const std::vector<strata::poly::Img>& seq_images_ref(const Engine* e, int s) {{
    return (s == e->bound_) ? e->images_ : e->seqs_[size_t(s)].images;
}}
static int seq_room_key_for(int64_t pos, int n) noexcept {{
    int key = 0;
    for (int64_t r = 1024; r < pos + n; r *= 2) ++key;
    return key;
}}
static int seq_room_for(const Engine* e, int64_t pos, int n) noexcept {{
    return int(std::min<int64_t>(int64_t(1024) << seq_room_key_for(pos, n), e->opt_.max_context));
}}

namespace gm {{
struct ImmaU8Meta {{ int dummy = 1; }};
struct ImmaU4DenseMeta {{ bool is_u3 = true; }};
struct ImmaCompactX {{ int rows = 0; }};
struct SymMtpHPtrs8 {{ const float* p[8]; }};
struct SymMtpHPtrs16 {{ const float* p[16]; }};
static ImmaU8Meta g_u8_meta;
static ImmaU4DenseMeta g_u4_meta;
static inline size_t imma_align16(size_t n) {{ return (n + 15u) & ~size_t(15u); }}
static inline size_t imma_compact_x_bytes(int n_in, int rows) {{
    return imma_align16(size_t(rows) * size_t(n_in)) +
           imma_align16(size_t(rows) * sizeof(float)) +
           imma_align16(size_t(rows) * sizeof(uint32_t));
}}
static const void* imma_lookup_u4_experts(Engine*, int) {{ return reinterpret_cast<const void*>(1); }}
static const ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) {{
    g_u4_meta.is_u3 = g_env.has_u3_out;
    return g_env.has_u3_out ? &g_u4_meta : nullptr;
}}
static const ImmaU8Meta* imma_lookup_u8(const void*) {{ return g_env.has_u8_dproj ? &g_u8_meta : nullptr; }}
static void* imma_lookup_decode_scratch(Engine*, size_t* b) {{
    static uint8_t scr[256 * 1024];
    *b = g_env.has_lds ? sizeof(scr) : 0;
    return g_env.has_lds ? scr : nullptr;
}}
static long long g_host_at[8][32];
static long long* sym_pp_host_at(int, int slot, size_t) {{ return g_host_at[slot & 7]; }}
static void sym_pp_wait_h2d_done(int, int) {{}}
static void sym_pp_mark_h2d_done(int, int, void*) {{}}
static const float* g_dev_hptrs[2][8];
static bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& hp, int cnt, void*, const float* const** out_d) {{
    ++g_tr.stage_hptrs_calls;
    g_tr.stage_hptrs_slot = slot;
    g_tr.stage_hptrs_cnt = cnt;
    for (int i = 0; i < cnt && i < 8; ++i) {{
        g_tr.staged_ptrs[i] = hp.p[i];
        g_dev_hptrs[slot & 1][i] = hp.p[i];
    }}
    *out_d = g_dev_hptrs[slot & 1];
    return true;
}}
static bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& hp, int cnt, void*, const float* const** out_d) {{
    ++g_tr.stage_hptrs_calls;
    g_tr.stage_hptrs_slot = slot;
    g_tr.stage_hptrs_cnt = cnt;
    for (int i = 0; i < cnt && i < 8; ++i) {{
        g_tr.staged_ptrs[i] = hp.p[i];
        g_dev_hptrs[slot & 1][i] = hp.p[i];
    }}
    *out_d = g_dev_hptrs[slot & 1];
    return true;
}}
static float* sym_pp_drw2b_combo_begin(int) noexcept {{ return nullptr; }}
static bool sym_pp_drw2b_combo_stage16(int, const SymMtpHPtrs16&, int, const int64_t*, const int64_t*, void*,
                                       float**, long long**, const float* const**) noexcept {{ return false; }}
static bool sym_pp_drw2b_d2h_async(int, void*, const void*, size_t, void*) noexcept {{ return false; }}
static bool sym_pp_drw2b_d2h_wait(int) noexcept {{ return true; }}
static bool imma_u8_eh_concat_compact_4096_dptrs(const float*, const float* const*, const float*, const float*,
                                                 int, int hc, int rows, float, void*, size_t, void*, ImmaCompactX* cx) {{
    if (!g_env.eh_compact_ret) return false;
    g_tr.ops.push_back("eh_compact_" + std::to_string(rows));
    cx->rows = rows * hc;
    return true;
}}
static bool imma_u8_decode_prequant(const ImmaU8Meta&, const ImmaCompactX& cx, float*, void*, float) {{
    g_tr.ops.push_back("dproj_preq_" + std::to_string(cx.rows));
    g_tr.dproj_preq_rows = cx.rows;
    return true;
}}
static bool sym_mtp_eh_concat_dptrs(const float*, const float* const*, const float*, const float*,
                                    float*, int, int, int m, float, void*) {{
    ++g_env.eh_fp32_calls;
    if (m > g_env.eh_fp32_max_m) g_env.eh_fp32_max_m = m;
    g_tr.ops.push_back("eh_fp32_" + std::to_string(m));
    return true;
}}
static bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta&, const float*, int m, Likeliest*,
                                  void*, size_t, void*, float, int) {{
    g_tr.ops.push_back("lmhead_" + std::to_string(m));
    g_tr.lmhead_rows = m;
    return true;
}}
static bool likeliest_rows_musa(const float*, int, int, Likeliest*, void*, size_t, void*) {{ return true; }}
}} // namespace gm

static bool mock_prep_all(void* ep, int, int hit_n, int sub_m, bool* out_any_sparse) noexcept {{
    auto* e = static_cast<Qwen4*>(ep);
    g_tr.ops.push_back("prep_all_" + std::to_string(hit_n) + "_" + std::to_string(sub_m));
    g_tr.prep_hit_n = hit_n;
    g_tr.prep_sub_m = sub_m;
    g_tr.prep_n_rows_of = e->n_rows_of_;
    g_tr.prep_rows.clear();
    if (e->rows_of_ && e->n_rows_of_ > 0) {{
        g_tr.prep_rows.assign(e->rows_of_, e->rows_of_ + e->n_rows_of_);
    }}
    if (out_any_sparse) *out_any_sparse = g_env.prep_sparse_out;
    return g_env.prep_ret;
}}
static void mock_attend_sub(void* ep, int, int sub_m, bool any_sparse) {{
    auto* e = static_cast<Qwen4*>(ep);
    g_tr.ops.push_back("attend_sub_" + std::to_string(sub_m));
    g_tr.attend_sub_m = sub_m;
    g_tr.attend_n_rows_of = e->n_rows_of_;
    g_tr.attend_any_sparse = any_sparse;
    g_tr.attend_rows_ptr = e->rows_of_;
    g_tr.attend_at_off = e->at_ - g_base.at;
    g_tr.attend_r_off = e->r_ - g_base.r;
    g_tr.attend_xn_off = e->xn_ - g_base.xn;
    g_tr.attend_inj_off = e->gr_inj_attn_ - g_base.inj;
    g_tr.attend_q_off = e->q_ - g_base.q;
    g_tr.attend_qg_off = e->qg_ - g_base.qg;
    g_tr.attend_idxq_off = e->idx_q_ - g_base.idx_q;
    if (g_env.throw_in_attend) throw std::runtime_error("injected attend_sub error");
}}
static bool (*herd_q4_drw2b_prep_all)(void*, int, int, int, bool*) noexcept = mock_prep_all;
static void (*herd_q4_drw2b_attend_sub)(void*, int, int, bool) = mock_attend_sub;

void Engine::gr_read(const Dev& d, float*, float*, void*, float*, int m) {{
    if (d.p == d_hc_head_.p) g_tr.ops.push_back("gr_head_" + std::to_string(m));
    else g_tr.ops.push_back("gr_attn_" + std::to_string(m));
}}
void Engine::gr_read_after_write(const Dev&, float*, float*, float*, float*, void*, float*, int m) {{
    g_tr.rows_of_cleared_before_ffn = (rows_of_ == nullptr && n_rows_of_ == 0);
    g_tr.ops.push_back("gr_ffn_" + std::to_string(m));
    if (g_env.throw_in_gr_ffn) throw std::runtime_error("injected gr_ffn error");
}}
void Engine::moe_router(Layer&, int m) {{
    g_tr.ops.push_back("moe_router_" + std::to_string(m));
    if (g_env.throw_in_moe) throw std::runtime_error("injected moe_router error");
}}
void Engine::moe_shared(Layer&, int, int m) {{ g_tr.ops.push_back("moe_shared_" + std::to_string(m)); }}
bool Engine::moe_card(Layer&, int, int m, bool, int, int, bool) {{
    g_tr.moe_defer_head_seen = g_allow_defer_moe_combine;
    g_tr.ops.push_back("moe_card_" + std::to_string(m));
    return true;
}}
void Engine::layer_tail(Layer&, int, int m) {{ g_tr.ops.push_back("layer_tail_" + std::to_string(m)); }}
void Engine::lin(const Dev&, const float*, float*, int m, void*) {{ g_tr.ops.push_back("lin_" + std::to_string(m)); }}

template <class Fn>
static void sym_pp_exec_graph(Qwen4* e, const std::vector<int>& wkey, bool, Fn&& fn) {{
    ++g_tr.exec_graph_calls;
    g_tr.last_wkey = wkey;
    struct RecGuard {{
        bool& rec;
        bool prev;
        ~RecGuard() {{ rec = prev; }}
    }} rg{{e->recording_, e->recording_}};
    e->recording_ = true;
    fn();
}}

static inline bool musa_drw2b_combo_h2d_enabled() noexcept {{ return false; }}
static inline bool musa_drw2b_d2h_stream_enabled() noexcept {{ return false; }}

{drw2b_fn.full}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ std::fprintf(stderr, "FAIL [%s]: %s\\n", tag_s, msg); return 1; }} }} while (0)

struct Fixture {{
    Qwen4 e;
    std::vector<float> cur_buf, hr_buf, r_buf, xn_buf, gr_xn_buf, inj_a_buf, inj_f_buf, ao_buf, q_buf, qg_buf, idxq_buf, logits_buf;
    std::vector<long long> at_buf;
    int st_obj = 1;
    int tag_dproj = 1, tag_enorm = 2, tag_hnorm = 3, tag_hc_a = 4, tag_hc_f = 5, tag_hc_h = 6, tag_out = 7;
    Likeliest d_dst[4]{{}}, h_dst[4]{{}};

    Fixture() : cur_buf(8 * 2048), hr_buf(24 * 2048), r_buf(8 * 8192), xn_buf(8 * 2048),
                gr_xn_buf(32 * 4096), inj_a_buf(8 * 4), inj_f_buf(8 * 4), ao_buf(8 * 2048),
                q_buf(8 * 4096), qg_buf(8 * 8192), idxq_buf(8 * 512), logits_buf(8 * 16384), at_buf(16) {{
        e.st_ = &st_obj;
        e.cur_ = cur_buf.data(); g_cur_addr = e.cur_;
        e.h_r_ = hr_buf.data();
        e.at_ = at_buf.data(); g_at_addr = e.at_;
        e.r_ = r_buf.data();
        e.xn_ = xn_buf.data();
        e.gr_xn_ = gr_xn_buf.data();
        e.gr_inj_attn_ = inj_a_buf.data();
        e.gr_inj_ffn_ = inj_f_buf.data();
        e.ao_ = ao_buf.data();
        e.q_ = q_buf.data();
        e.qg_ = qg_buf.data();
        e.idx_q_ = idxq_buf.data();
        e.logits_ = logits_buf.data();
        e.d_proj_.p = &tag_dproj;
        e.d_enorm_.p = &tag_enorm;
        e.d_hnorm_.p = &tag_hnorm;
        e.output_.p = &tag_out;
        e.d_hc_head_.p = &tag_hc_h;
        e.layers_.resize(41);
        e.blocks_.resize(41);
        e.blocks_[40].hc_attn.p = &tag_hc_a;
        e.blocks_[40].hc_ffn.p = &tag_hc_f;
        e.seqs_.resize(10);
        for (int s = 0; s < 10; ++s) {{
            e.seqs_[size_t(s)].pos = 200 + s * 13;
            e.seqs_[size_t(s)].hn_mem.resize(3u * 8192u, float(s));
        }}
        e.hold(0);
        g_base.at = e.at_; g_base.r = e.r_; g_base.xn = e.xn_; g_base.inj = e.gr_inj_attn_;
        g_base.q = e.q_; g_base.qg = e.qg_; g_base.idx_q = e.idx_q_;
        g_h_dst_addr = h_dst;
    }}

    bool ptrs_restored() const {{
        return e.at_ == g_base.at && e.r_ == g_base.r && e.xn_ == g_base.xn &&
               e.gr_inj_attn_ == g_base.inj && e.q_ == g_base.q && e.qg_ == g_base.qg &&
               e.idx_q_ == g_base.idx_q && e.rows_of_ == nullptr && e.n_rows_of_ == 0 &&
               e.bound_ == 0 && !e.whole_rec_ && !e.recording_ && !g_allow_defer_moe_combine;
    }}
}};

static int verify_valid_case(const char* tag_s,
                             const std::vector<int>& hs, const std::vector<int32_t>& ht, const std::vector<int64_t>& hp,
                             const std::vector<int>& ss, const std::vector<int32_t>& st, const std::vector<int>& shn,
                             int slot, bool sparse_out, std::vector<int>* out_wkey = nullptr) {{
    Fixture fx;
    auto& e = fx.e;
    g_env = MockEnv{{}};
    g_env.prep_sparse_out = sparse_out;
    herd_q4_drw2b_prep_all = mock_prep_all;
    herd_q4_drw2b_attend_sub = mock_attend_sub;
    g_tr.clear();

    const int hit_n = int(hs.size());
    const int sub_m = int(ss.size());
    const int tot_m = hit_n + sub_m;
    const int* hit_seqs = hs.data();
    const int32_t* hit_toks = ht.data();
    const int64_t* hit_pos = hp.data();
    const int* sub_seqs = ss.data();
    const int32_t* sub_toks = st.data();
    const int* sub_hn_offs = shn.data();
    Likeliest* d_dst = fx.d_dst;
    Likeliest* h_dst = fx.h_dst;

    // Set sub seq positions to hit_pos + 1 for hit slots (after kept=2), so pos_old+1 == new_pos-1!
    for (int j = 0; j < hit_n; ++j) {{
        e.seqs_[size_t(hs[size_t(j)])].pos = hp[size_t(j)] + 1;
    }}

    const bool ok = {call_expr};
    CHECK(ok, "expected DRW2B to succeed");
    CHECK(fx.ptrs_restored(), "RAII failed to restore all 7 pointers / rows_of_ / flags after normal return!");

    // Verify 1x cur_ H2D & exact token embedding order [hit_0..hit_{{h-1}}, sub_0..sub_{{m-1}}]
    CHECK(g_tr.h2d_cur_calls == 1, "expected exactly 1 cur_ H2D");
    CHECK(g_tr.cur_row0_vals.size() == size_t(tot_m), "cur_ H2D row count mismatch");
    for (int j = 0; j < hit_n; ++j) CHECK(g_tr.cur_row0_vals[size_t(j)] == float(ht[size_t(j)]), "hit embed mismatch");
    for (int j = 0; j < sub_m; ++j) CHECK(g_tr.cur_row0_vals[size_t(hit_n + j)] == float(st[size_t(j)]), "sub embed mismatch");

    // Verify 1x at_ H2D & exact (pos, turn) layout: hit -> pos_old+1, sub -> seq_pos
    CHECK(g_tr.h2d_at_calls == 1, "expected exactly 1 at_ H2D");
    CHECK(g_tr.at_vals.size() == size_t(2 * tot_m), "at_ H2D length mismatch");
    for (int j = 0; j < hit_n; ++j) {{
        CHECK(g_tr.at_vals[size_t(2 * j)] == hp[size_t(j)], "hit at_ pos mismatch (must be pos_old+1, NOT new_pos+1!)");
        CHECK(g_tr.at_vals[size_t(2 * j + 1)] == hp[size_t(j)], "hit at_ turn mismatch");
    }}
    for (int j = 0; j < sub_m; ++j) {{
        int64_t sp = e.seqs_[size_t(ss[size_t(j)])].pos;
        CHECK(g_tr.at_vals[size_t(2 * (hit_n + j))] == sp, "sub at_ pos mismatch");
        CHECK(g_tr.at_vals[size_t(2 * (hit_n + j) + 1)] == sp, "sub at_ turn mismatch");
    }}

    // Verify 8-ptr staging: hit -> hn[s] + 1*dh, sub -> hn[s] + sub_hn_offs[k]*dh!
    CHECK(g_tr.stage_hptrs_calls == 1, "expected 1 sym_pp_stage_drw2b_hptrs call");
    CHECK(g_tr.stage_hptrs_slot == (slot & 1), "stage_hptrs slot_bit mismatch");
    CHECK(g_tr.stage_hptrs_cnt == tot_m, "stage_hptrs count mismatch");
    const size_t dh = 8192u;
    for (int j = 0; j < hit_n; ++j) {{
        const float* exp_p = e.seqs_[size_t(hs[size_t(j)])].hn_mem.data() + dh;
        CHECK(g_tr.staged_ptrs[j] == exp_p, "hit h_ptr MUST point to hn + 1*dh (NOT +2*dh or +0)!");
    }}
    for (int j = 0; j < sub_m; ++j) {{
        const float* exp_p = e.seqs_[size_t(ss[size_t(j)])].hn_mem.data() + size_t(shn[size_t(j)]) * dh;
        CHECK(g_tr.staged_ptrs[hit_n + j] == exp_p, "sub h_ptr MUST point to hn + sub_hn_offs[k]*dh!");
    }}

    // Verify wkey namespace 0x44523242 & hit_n/sub_m/seqs presence
    CHECK(g_tr.exec_graph_calls == 1, "expected 1 sym_pp_exec_graph");
    CHECK(!g_tr.last_wkey.empty() && g_tr.last_wkey[0] == 0x44523242, "wkey[0] must be 0x44523242 ('DR2B')");
    if (out_wkey) *out_wkey = g_tr.last_wkey;

    // Verify exact prep_all rows_of_ layout & attend_sub 7-pointer shift offsets!
    CHECK(g_tr.prep_hit_n == hit_n && g_tr.prep_sub_m == sub_m && g_tr.prep_n_rows_of == tot_m, "prep_all args mismatch");
    CHECK(int(g_tr.prep_rows.size()) == tot_m, "prep_rows len mismatch");
    for (int j = 0; j < hit_n; ++j) {{
        CHECK(g_tr.prep_rows[size_t(j)].seq == hs[size_t(j)] && g_tr.prep_rows[size_t(j)].pos == hp[size_t(j)],
              "prep_rows hit entry mismatch");
    }}
    for (int j = 0; j < sub_m; ++j) {{
        int64_t sp = e.seqs_[size_t(ss[size_t(j)])].pos;
        CHECK(g_tr.prep_rows[size_t(hit_n + j)].seq == ss[size_t(j)] && g_tr.prep_rows[size_t(hit_n + j)].pos == sp,
              "prep_rows sub entry mismatch");
    }}
    CHECK(g_tr.attend_sub_m == sub_m && g_tr.attend_n_rows_of == sub_m, "attend_sub rows mismatch");
    CHECK(g_tr.attend_any_sparse == sparse_out, "attend_sub any_sparse forwarding mismatch");
    CHECK(g_tr.attend_at_off == 2 * hit_n, "attend_sub e->at_ shift != 2*hit_n");
    CHECK(g_tr.attend_r_off == ptrdiff_t(hit_n) * 8192, "attend_sub e->r_ shift != hit_n*dh");
    CHECK(g_tr.attend_xn_off == ptrdiff_t(hit_n) * 2048, "attend_sub e->xn_ shift != hit_n*e_row");
    CHECK(g_tr.attend_inj_off == ptrdiff_t(hit_n) * 4, "attend_sub e->gr_inj_attn_ shift != hit_n*hc");
    CHECK(g_tr.attend_q_off == ptrdiff_t(hit_n) * 4096, "attend_sub e->q_ shift != hit_n*hq");
    CHECK(g_tr.attend_qg_off == ptrdiff_t(hit_n) * 8192, "attend_sub e->qg_ shift != hit_n*2*hq");
    CHECK(g_tr.attend_idxq_off == ptrdiff_t(hit_n) * 512, "attend_sub e->idx_q_ shift != hit_n*iq");
    CHECK(g_tr.rows_of_cleared_before_ffn, "e->rows_of_ MUST be cleared before gr_read_after_write(hc_ffn) / MoE!");
    CHECK(g_tr.moe_defer_head_seen, "g_allow_defer_moe_combine must be true inside blk.40 MoE!");
    CHECK(g_tr.dproj_preq_rows == tot_m * 4, "d_proj prequant rows must equal tot_m*hc");
    CHECK(g_tr.lmhead_rows == sub_m, "lmhead rows must equal sub_m (NOT tot_m!)");
    CHECK(g_tr.d2h_dst_calls == 1 && g_tr.d2h_dst_bytes == size_t(sub_m) * sizeof(Likeliest), "D2H picks size mismatch");

    // Verify exact ordering inside graph
    const std::vector<std::string> exp_ops = {{
        "eh_compact_" + std::to_string(tot_m),
        "dproj_preq_" + std::to_string(tot_m * 4),
        "gr_attn_" + std::to_string(tot_m),
        "prep_all_" + std::to_string(hit_n) + "_" + std::to_string(sub_m),
        "attend_sub_" + std::to_string(sub_m),
        "gr_ffn_" + std::to_string(sub_m),
        "moe_router_" + std::to_string(sub_m),
        "moe_shared_" + std::to_string(sub_m),
        "moe_card_" + std::to_string(sub_m),
        "layer_tail_" + std::to_string(sub_m),
        "gr_head_" + std::to_string(sub_m),
        "lmhead_" + std::to_string(sub_m),
        "d2h_picks",
    }};
    CHECK(g_tr.ops == exp_ops, "DRW2B graph op sequence mismatch");
    return 0;
}}

int main(int argc, char** argv) {{
    const std::string mode = (argc > 1) ? std::string(argv[1]) : "main";

    if (mode == "fp16_off") {{
        const char* tag_s = "fp16_kv_off_guard";
        Fixture fx;
        auto& e = fx.e;
        g_env = MockEnv{{}};
        herd_q4_drw2b_prep_all = mock_prep_all;
        herd_q4_drw2b_attend_sub = mock_attend_sub;
        int hit_seqs[2] = {{1, 2}}, sub_seqs[2] = {{1, 2}}, sub_hn_offs[2] = {{2, 2}};
        int32_t hit_toks[2] = {{11, 12}}, sub_toks[2] = {{21, 22}};
        int64_t hit_pos[2] = {{213, 226}};
        int hit_n = 2, sub_m = 2, slot = 0;
        Likeliest* d_dst = fx.d_dst; Likeliest* h_dst = fx.h_dst;
        g_tr.clear();
        const bool ok = {call_expr};
        CHECK(!ok, "HERD_MUSA_QSA_FP16_KV!=1 MUST fail-closed and return false!");
        CHECK(g_tr.h2d_cur_calls == 0 && g_tr.exec_graph_calls == 0, "fp16_off guard leaked H2D or graph exec!");
        std::printf("DRW2B_FP16_OFF_OK\\n");
        return 0;
    }}

    if (mode == "gr_xn_oob") {{
        // Adversarial Witness #28 (Algorithm G: buf_rows_=8, tot_m=6 > buf_rows_/2=4 => !gr_xn_fits,
        // work_b sufficient for compact_x, BUT imma_u8_eh_concat_compact_4096_dptrs returns false e.g. HERD_MUSA_U8_EH_COMPACT=0!).
        // Contract: MUST NEVER invoke sym_mtp_eh_concat_dptrs(m=6) writing 6*hc*4096 floats into 4*hc*4096-sized e->gr_xn_!
        const char* tag_s = "adv_gr_xn_oob_when_eh_compact_fails";
        Fixture fx;
        auto& e = fx.e;
        e.buf_rows_ = 8; // e->gr_xn_ holds buf_rows_*hc*2048 = 4*hc*4096 floats -> max 4 rows!
        e.rows_ = 32;
        g_env = MockEnv{{}};
        g_env.eh_compact_ret = false; // simulates HERD_MUSA_U8_EH_COMPACT=0 or prequant refusal
        herd_q4_drw2b_prep_all = mock_prep_all;
        herd_q4_drw2b_attend_sub = mock_attend_sub;
        int hit_seqs[2] = {{1, 2}}, sub_seqs[4] = {{1, 2, 3, 4}}, sub_hn_offs[4] = {{2, 2, 1, 1}};
        int32_t hit_toks[2] = {{11, 12}}, sub_toks[4] = {{21, 22, 23, 24}};
        int64_t hit_pos[2] = {{213, 226}};
        int hit_n = 2, sub_m = 4, slot = 0; // tot_m = 6 > buf_rows_/2 = 4!
        Likeliest* d_dst = fx.d_dst; Likeliest* h_dst = fx.h_dst;
        g_tr.clear();
        bool ok = false;
        try {{
            ok = {call_expr};
        }} catch (const std::runtime_error&) {{
            ok = false;
        }}
        CHECK(g_env.eh_fp32_max_m <= e.buf_rows_ / 2,
              "R4_GR_XN_OOB_WRITE: sym_mtp_eh_concat_dptrs wrote tot_m=6 > buf_rows_/2=4 rows into e->gr_xn_ (GPU buffer overflow)!");
        CHECK(!ok, "R4_GR_XN_OOB_RETURNED_TRUE: must fail-closed (return false or throw) when !gr_xn_fits and eh_compact unavailable!");
        CHECK(fx.ptrs_restored(), "pointers corrupted after gr_xn_oob refusal");
        std::printf("DRW2B_GR_XN_OOB_GUARD_OK\\n");
        return 0;
    }}

    if (mode == "emb_ev_fail") {{
        // Adversarial Witness #29 (Algorithm G: cudaEventRecord on ev_drw2b_emb fails on call 1,
        // then call 2 reuses the SAME slot_bit!).
        // Contract: MUST NOT silently ignore cudaEventRecord failure, leave armed=false, return true,
        // and overwrite in-flight pinned h_drw2b_emb on next reuse without sync!
        const char* tag_s = "adv_h_emb_event_record_failure";
        Fixture fx;
        auto& e = fx.e;
        g_env = MockEnv{{}};
        g_env.fail_event_record = true;
        herd_q4_drw2b_prep_all = mock_prep_all;
        herd_q4_drw2b_attend_sub = mock_attend_sub;
        int hit_seqs[2] = {{1, 2}}, sub_seqs[2] = {{1, 2}}, sub_hn_offs[2] = {{2, 2}};
        int32_t hit_toks[2] = {{11, 12}}, sub_toks[2] = {{21, 22}};
        int64_t hit_pos[2] = {{213, 226}};
        int hit_n = 2, sub_m = 2, slot = 0;
        Likeliest* d_dst = fx.d_dst; Likeliest* h_dst = fx.h_dst;
        const bool ok1 = {call_expr};
        // If call 1 returned true despite failing cudaEventRecord, check whether call 2 on same slot
        // performs an unsynchronized overwrite (0 syncs + H2D)!
        g_env.fail_event_record = false;
        const int syncs_before = g_env.event_sync_calls;
        g_tr.clear();
        const bool ok2 = {call_expr};
        const int syncs_on_reuse = g_env.event_sync_calls - syncs_before;
        if (ok1 && ok2 && syncs_on_reuse == 0 && g_tr.h2d_cur_calls > 0) {{
            std::fprintf(stderr, "FAIL [%s]: R4_H_EMB_DMA_RACE: cudaEventRecord failed on call 1 yet returned true with armed=false, then call 2 overwrote pinned h_drw2b_emb with 0 syncs!\\n", tag_s);
            return 1;
        }}
        if (ok1 && g_env.event_record_calls > 0 && syncs_on_reuse == 0) {{
            std::fprintf(stderr, "FAIL [%s]: R4_H_EMB_EV_RECORD_IGNORED: cudaEventRecord failure was silently ignored (neither returned false nor synced/poisoned slot)!\\n", tag_s);
            return 1;
        }}
        std::printf("DRW2B_EMB_EV_FAIL_GUARD_OK\\n");
        return 0;
    }}

    std::vector<int> wk_h0, wk_h1, wk_h01_a, wk_h01_b, wk_slot1, wk_b8_a, wk_b8_b;
    // 1..9: B=4 and B=8 valid layout & wkey witnesses
    if (verify_valid_case("b4_hit0_only",   {{1}},       {{11}},       {{213}},           {{1,2}},     {{21,22}}, {{2,1}},     0, false, &wk_h0)) return 1;
    if (verify_valid_case("b4_hit1_only",   {{2}},       {{12}},       {{226}},           {{1,2}},     {{21,22}}, {{1,2}},     0, false, &wk_h1)) return 1;
    if (verify_valid_case("b4_hit2_hn22",   {{1,2}},     {{11,12}},    {{213,226}},       {{1,2}},     {{21,22}}, {{2,2}},     0, false, &wk_h01_a)) return 1;
    if (verify_valid_case("b4_hit2_hn10",   {{1,2}},     {{11,12}},    {{213,226}},       {{1,2}},     {{21,22}}, {{1,0}},     0, true,  &wk_h01_b)) return 1;
    if (verify_valid_case("b4_hit2_slot1",  {{1,2}},     {{11,12}},    {{213,226}},       {{1,2}},     {{21,22}}, {{2,2}},     1, false, &wk_slot1)) return 1;
    if (verify_valid_case("b8_hit1_sub4",   {{1}},       {{11}},       {{213}},           {{1,2,3,4}}, {{21,22,23,24}}, {{2,1,1,1}}, 0, false)) return 1;
    if (verify_valid_case("b8_hit2_sub4",   {{1,3}},     {{11,13}},    {{213,239}},       {{1,2,3,4}}, {{21,22,23,24}}, {{2,1,2,1}}, 0, false, &wk_b8_a)) return 1;
    if (verify_valid_case("b8_hit3_sub4",   {{1,2,4}},   {{11,12,14}}, {{213,226,252}},   {{1,2,3,4}}, {{21,22,23,24}}, {{2,2,1,2}}, 1, true,  &wk_b8_b)) return 1;
    if (verify_valid_case("b8_hit4_sub4",   {{1,2,3,4}}, {{11,12,13,14}}, {{213,226,239,252}}, {{1,2,3,4}}, {{21,22,23,24}}, {{2,2,2,2}}, 0, false)) return 1;

    // 10..14: wkey collision & zero-key-bloat invariants
    {{
        const char* tag_s = "wkey_invariants";
        CHECK(wk_h0 != wk_h1, "WKEY COLLISION: hit={{1}} and hit={{2}} MUST NOT share the same DRW2B wkey!");
        CHECK(wk_h0 != wk_h01_a, "WKEY COLLISION: hit={{1}} and hit={{1,2}} MUST NOT share the same DRW2B wkey!");
        CHECK(wk_h01_a == wk_h01_b, "WKEY BLOAT: changing sub_hn_offs MUST NOT change DRW2B wkey (indirect d_h_ptrs)!");
        CHECK(wk_h01_a != wk_slot1, "WKEY COLLISION: slot 0 and slot 1 MUST have distinct DRW2B wkeys!");
        CHECK(wk_b8_a != wk_b8_b, "WKEY COLLISION: distinct B=8 hit subsets MUST have distinct DRW2B wkeys!");
    }}

    // 15..17: Exception RAII restoration across 3 throw sites (attend_sub, gr_ffn, moe_router)
    for (int site = 0; site < 3; ++site) {{
        const char* tag_s = (site == 0) ? "raii_throw_attend" : (site == 1) ? "raii_throw_ffn" : "raii_throw_moe";
        Fixture fx;
        auto& e = fx.e;
        g_env = MockEnv{{}};
        if (site == 0) g_env.throw_in_attend = true;
        if (site == 1) g_env.throw_in_gr_ffn = true;
        if (site == 2) g_env.throw_in_moe = true;
        herd_q4_drw2b_prep_all = mock_prep_all;
        herd_q4_drw2b_attend_sub = mock_attend_sub;
        int hit_seqs[2] = {{1, 2}}, sub_seqs[2] = {{1, 2}}, sub_hn_offs[2] = {{2, 2}};
        int32_t hit_toks[2] = {{11, 12}}, sub_toks[2] = {{21, 22}};
        int64_t hit_pos[2] = {{213, 226}};
        int hit_n = 2, sub_m = 2, slot = 0;
        Likeliest* d_dst = fx.d_dst; Likeliest* h_dst = fx.h_dst;
        bool caught = false;
        try {{ (void)({call_expr}); }} catch (const std::runtime_error&) {{ caught = true; }}
        CHECK(caught, "expected injected exception to propagate");
        CHECK(fx.ptrs_restored(), "RAII LEAK ON EXCEPTION: 1+ of the 7 shifted pointers or rows_of_ was NOT restored!");
    }}

    // 18..30: 13 fail-closed guard witnesses (must return false with 0 H2D & 0 graph exec!)
    for (int gc = 0; gc < 13; ++gc) {{
        const char* tag_s = "fail_closed_guard";
        Fixture fx;
        auto& e = fx.e;
        g_env = MockEnv{{}};
        herd_q4_drw2b_prep_all = mock_prep_all;
        herd_q4_drw2b_attend_sub = mock_attend_sub;
        int hit_seqs[4] = {{1, 2, 3, 4}}, sub_seqs[4] = {{1, 2, 3, 4}}, sub_hn_offs[4] = {{2, 2, 2, 2}};
        int32_t hit_toks[4] = {{11, 12, 13, 14}}, sub_toks[4] = {{21, 22, 23, 24}};
        int64_t hit_pos[4] = {{213, 226, 239, 252}};
        int hit_n = 2, sub_m = 2, slot = 0;
        Likeliest* d_dst = fx.d_dst; Likeliest* h_dst = fx.h_dst;

        if (gc == 0) hit_n = 0;
        else if (gc == 1) hit_n = 5;
        else if (gc == 2) sub_m = 1;
        else if (gc == 3) sub_m = 5;
        else if (gc == 4) {{ e.buf_rows_ = 5; hit_n = 2; sub_m = 4; }} // tot_m=6 > buf_rows_=5!
        else if (gc == 5) {{ e.rows_ = 12; hit_n = 2; sub_m = 2; }}    // tot_m*hc=16 > rows_=12!
        else if (gc == 6) herd_q4_drw2b_prep_all = nullptr;
        else if (gc == 7) herd_q4_drw2b_attend_sub = nullptr;
        else if (gc == 8) e.opt_.dump = true;
        else if (gc == 9) e.basinkv_flag_ = true;
        else if (gc == 10) {{ e.seqs_[1].pos = 4096; }} // pos+1 > max_context!
        else if (gc == 11) g_env.drw2b_on = false;
        else if (gc == 12) e.recording_ = true;

        g_tr.clear();
        const bool ok = {call_expr};
        if (ok) {{ std::fprintf(stderr, "FAIL [guard_%d]: expected false, got true\\n", gc); return 1; }}
        if (g_tr.exec_graph_calls != 0 || g_tr.h2d_cur_calls != 0) {{
            std::fprintf(stderr, "FAIL [guard_%d]: rejected call leaked H2D=%d or graph=%d\\n",
                         gc, g_tr.h2d_cur_calls, g_tr.exec_graph_calls);
            return 1;
        }}
        if (gc != 12) CHECK(fx.ptrs_restored(), "guard failure mutated engine pointers");
    }}

    std::printf("DRW2B_LIVE_LAYOUT_WKEY_RAII_OK\\n");
    return 0;
}}
"""
    try:
        bin_path = compile_cpp20(cpp, tag)
    except AssertionError as exc:
        return [f"R4_DRW2B_COMPILE_FAIL: {exc}"]

    errs: List[str] = []
    env_fp16 = dict(os.environ)
    env_fp16["HERD_MUSA_QSA_FP16_KV"] = "1"
    for k in ("HERD_MUSA_MTP_DRAFT", "HERD_MUSA_BATCHED_DRAFT", "HERD_MUSA_BATCHED_DRAFT_ROWS"):
        env_fp16.pop(k, None)

    # Mode 1: Main layout + wkey + RAII + 13 fail-closed guards (with FP16 KV active)
    res_main = subprocess.run([str(bin_path), "main"], env=env_fp16, capture_output=True, text=True)
    if res_main.returncode != 0 or "DRW2B_LIVE_LAYOUT_WKEY_RAII_OK" not in res_main.stdout:
        errs.append(
            f"R4_DRW2B_MAIN_FAIL: rc={res_main.returncode} stderr={res_main.stderr.strip()}"
        )

    # Mode 2: HERD_MUSA_QSA_FP16_KV unset / "0" MUST fail-closed (0 H2D, 0 graph)
    for fp_lbl, fp_val in (("unset", None), ("zero", "0")):
        env_off = dict(env_fp16)
        if fp_val is None:
            env_off.pop("HERD_MUSA_QSA_FP16_KV", None)
        else:
            env_off["HERD_MUSA_QSA_FP16_KV"] = fp_val
        res_off = subprocess.run([str(bin_path), "fp16_off"], env=env_off, capture_output=True, text=True)
        if res_off.returncode != 0 or "DRW2B_FP16_OFF_OK" not in res_off.stdout:
            errs.append(
                f"R4_DRW2B_FP16_OFF_FAIL [{fp_lbl}]: rc={res_off.returncode} stderr={res_off.stderr.strip()}"
            )

    # Mode 3: Adversarial Witness #28 (gr_xn OOB when !gr_xn_fits & eh_compact unavailable)
    res_oob = subprocess.run([str(bin_path), "gr_xn_oob"], env=env_fp16, capture_output=True, text=True)
    if res_oob.returncode != 0 or "DRW2B_GR_XN_OOB_GUARD_OK" not in res_oob.stdout:
        errs.append(
            f"R4_DRW2B_GR_XN_OOB_FAIL: rc={res_oob.returncode} stderr={res_oob.stderr.strip()}"
        )

    # Mode 4: Adversarial Witness #29 (h_drw2b_emb cudaEventRecord failure -> DMA race)
    res_ev = subprocess.run([str(bin_path), "emb_ev_fail"], env=env_fp16, capture_output=True, text=True)
    if res_ev.returncode != 0 or "DRW2B_EMB_EV_FAIL_GUARD_OK" not in res_ev.stdout:
        errs.append(
            f"R4_DRW2B_EMB_EV_FAIL: rc={res_ev.returncode} stderr={res_ev.stderr.strip()}"
        )
    return errs


# =============================================================================
# Section 6: Clean Contract Reference Fixture (only used for R5 mutant self-check
#            when live tree is still RED pre-implementation; live tree is ALWAYS
#            mutated directly once Wave X9-B2 symbols exist!)
# =============================================================================

REFERENCE_CLEAN_SEAMS = r"""
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((weak)) bool herd_q4_drw2b_prep_all(void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2b_attend_sub(void* engine_ptr, int il, int sub_m, bool any_sparse);

static bool musa_upload_as_sym_tp2(Engine* e, const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                                   bool is_nextn, bool is_draft_block, bool u4_dense_on, bool all_u4_on,
                                   int draft_dense_u8_mode, bool draft_dense_u8_on) {
    const int n_out_pad = 2048;
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_large_u4_cand =
        (t->type == ggml_q4_K) ||
        (all_u4_on && (is_shexp ||
                       name.find("ssm_out") != std::string::npos ||
                       name.find("attn_output") != std::string::npos ||
                       name.find("attn_q.weight") != std::string::npos ||
                       name.find("attn_qkv_gate") != std::string::npos));
    bool use_u4_s = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_nextn && draft_dense_u8_on) use_u4_s = false;
        else if (is_draft_block && draft_dense_u8_mode == 1) use_u4_s = false;
        else if (is_beta_alpha) use_u4_s = false;
        else use_u4_s = is_large_u4_cand;
    }
    return use_u4_s;
}

bool musa_upload_as(Engine* e, const TensorInfo* t, const std::string& name) {
    const bool is_output = (name == "output.weight");
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_router = (name.find("ffn_gate_inp") != std::string::npos) && !is_shexp;
    const bool is_nextn = (name.find("nextn.") != std::string::npos);
    const std::string draft_blk_prefix = (e && e->n_layer_ > 0) ? ("blk." + std::to_string(e->n_layer_) + ".") : std::string();
    const bool is_draft_block = is_nextn || (!draft_blk_prefix.empty() && name.rfind(draft_blk_prefix, 0) == 0);
    static const int draft_dense_u8_mode = [] {
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0]) {
            if (v[0] == '0' && v[1] == '\0') return 1;
            if (v[0] == '1' && v[1] == '\0') return 2;
        }
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '1' && v[1] == '\0') return 1;
        if (v && v[0] == 'e' && v[1] == 'h' && v[2] == '\0') return 2;
        return 1;
    }();
    const bool draft_dense_u8_on = (draft_dense_u8_mode >= 1);
    const bool is_large_u4_candidate =
        (t->type == ggml_q4_K) ||
        (all_u4_on && (is_shexp ||
                       name.find("ssm_out") != std::string::npos ||
                       name.find("attn_output") != std::string::npos ||
                       name.find("attn_q.weight") != std::string::npos ||
                       name.find("attn_qkv_gate") != std::string::npos));
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_output) use_u4 = (output_mode == 4);
        else if (is_nextn && draft_dense_u8_on) use_u4 = false;
        else if (is_draft_block && draft_dense_u8_mode == 1) use_u4 = false;
        else if (is_hc) use_u4 = (hc_mode == 4);
        else if (is_beta_alpha || is_router) use_u4 = false;
        else use_u4 = is_large_u4_candidate;
    }
    return use_u4;
}

bool musa_drw2b_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2B='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

bool sym_pp_draft_rows_batch(Qwen4*, const int*, const int32_t*, int, bool = false) { return true; }
bool sym_pp_draft_batch_fused_argmax(Qwen4*, const int*, const int32_t*, int, Likeliest*, Likeliest*, int = 0, bool = false, const int* = nullptr) { return true; }

bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e,
                                              const int* hit_seqs, const int32_t* hit_toks,
                                              const int64_t* hit_pos, int hit_n,
                                              const int* sub_seqs, const int32_t* sub_toks,
                                              const int* sub_hn_offs, int sub_m,
                                              Likeliest* d_dst, Likeliest* h_dst,
                                              int drbt_slot = 0) {
    static const bool fp16_kv_env_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_KV");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (!musa_drw2b_enabled() || !fp16_kv_env_on || !e || !hit_seqs || !hit_toks || !hit_pos || !sub_seqs || !sub_toks || !d_dst || !h_dst)
        return false;
    if (!herd_q4_drw2b_prep_all || !herd_q4_drw2b_attend_sub) return false;
    if (hit_n < 1 || hit_n > 4 || sub_m < 2 || sub_m > 4) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m > 8 || tot_m > e->buf_rows_ || tot_m * e->hc_ > e->rows_) return false;
    if (!e->all_cached() || e->opt_.dump || e->recording_ || e->bell_ || e->card_far_ || e->basinkv_on() || e->kv_ring() > 0) return false;
    if (!e->images_.empty() || !e->cur_ || !e->at_ || !e->hn_ || !e->d_enorm_.p || !e->d_hnorm_.p) return false;
    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds || !u8_dproj) return false;
    const bool gr_xn_fits = (tot_m <= std::max(1, e->buf_rows_ / 2));

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    Engine::Row all_rows[8]{};
    long long all_pos[8]{};
    gm::SymMtpHPtrs8 h_ptrs8{};
    for (int j = 0; j < hit_n; ++j) {
        const int sk = hit_seqs[j];
        if (sk < 0 || sk >= e->sequences() || hit_pos[j] < 0 || hit_pos[j] >= e->opt_.max_context) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        all_pos[j] = hit_pos[j];
        h_ptrs8.p[j] = hn_k + dh;
        all_rows[j] = {sk, hit_pos[j], nullptr};
    }
    for (int j = 0; j < sub_m; ++j) {
        const int sk = sub_seqs[j];
        if (sk < 0 || sk >= e->sequences()) return false;
        const int64_t pk = seq_pos_ref(e, sk);
        if (pk + 1 > e->opt_.max_context || pk >= seq_room_for(e, pk, 1)) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        const int hoff = (sub_hn_offs && sub_hn_offs[j] >= 0 && sub_hn_offs[j] <= 2) ? sub_hn_offs[j] : 0;
        all_pos[hit_n + j] = pk;
        h_ptrs8.p[hit_n + j] = hn_k + size_t(hoff) * dh;
        all_rows[hit_n + j] = {sk, pk, nullptr};
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;
    static float* h_emb[2] = {nullptr, nullptr};
    static cudaEvent_t ev_emb[2] = {nullptr, nullptr};
    static bool ev_emb_armed[2] = {false, false};
    static bool ev_emb_unusable[2] = {false, false};
    if (ev_emb_unusable[slot_bit]) return false;
    if (!h_emb[slot_bit]) {
        if (cudaHostAlloc(&h_emb[slot_bit], 8u * e_row * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    if (!ev_emb[slot_bit]) {
        if (cudaEventCreateWithFlags(&ev_emb[slot_bit], cudaEventDisableTiming) != cudaSuccess) return false;
    } else if (ev_emb_armed[slot_bit]) {
        if (cudaEventSynchronize(ev_emb[slot_bit]) != cudaSuccess) return false;
        ev_emb_armed[slot_bit] = false;
    }
    for (int j = 0; j < hit_n; ++j) e->embed(hit_toks[j], h_emb[slot_bit] + size_t(j) * e_row);
    for (int j = 0; j < sub_m; ++j) e->embed(sub_toks[j], h_emb[slot_bit] + size_t(hit_n + j) * e_row);
    if (cudaMemcpyAsync(e->cur_, h_emb[slot_bit], size_t(tot_m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    if (cudaEventRecord(ev_emb[slot_bit], st) != cudaSuccess) {
        ev_emb_unusable[slot_bit] = true;
        return false;
    }
    ev_emb_armed[slot_bit] = true;

    const int at_slot = 4 + slot_bit;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(tot_m) * 2u);
    if (!h_at) return false;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int j = 0; j < tot_m; ++j) { h_at[2 * j] = all_pos[j]; h_at[2 * j + 1] = all_pos[j]; }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(tot_m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    const float* const* d_h_ptrs = nullptr;
    if (!gm::sym_pp_stage_drw2b_hptrs(slot_bit, h_ptrs8, tot_m, e->st_, &d_h_ptrs)) return false;

    std::vector<int> wkey;
    wkey.push_back(0x44523242);
    wkey.push_back(hit_n);
    wkey.push_back(sub_m);
    wkey.push_back(dr);
    wkey.push_back(slot_bit);
    for (int i = 0; i < tot_m; ++i) { wkey.push_back(all_rows[i].seq); wkey.push_back(seq_room_key_for(all_pos[i], 1)); }

    sym_pp_exec_graph(e, wkey, true, [&] {
        struct Drw2bShiftGuard {
            Qwen4* q4;
            long long* at; float* r; float* xn; float* inj; float* q; float* qg; float* idx_q;
            bool whole_rec;
            ~Drw2bShiftGuard() {
                q4->at_ = at; q4->r_ = r; q4->xn_ = xn; q4->gr_inj_attn_ = inj;
                q4->q_ = q; q4->qg_ = qg; q4->idx_q_ = idx_q;
                q4->rows_of_ = nullptr; q4->n_rows_of_ = 0;
                q4->whole_rec_ = whole_rec;
            }
        } sg{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_, e->q_, e->qg_, e->idx_q_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        e->whole_rec_ = e->recording_;
        auto& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        bool dproj_fused_done = false;
        {
            gm::ImmaCompactX dproj_cx{};
            if (gm::imma_u8_eh_concat_compact_4096_dptrs(
                    e->cur_, d_h_ptrs, static_cast<const float*>(e->d_enorm_.p),
                    static_cast<const float*>(e->d_hnorm_.p), e->n_embd_, e->hc_, tot_m,
                    e->rms_eps_, lds, imma_work_scratch_bytes(lds_b), e->st_, &dproj_cx) &&
                gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                dproj_fused_done = true;
            }
        }
        if (!dproj_fused_done) {
            if (!gr_xn_fits) throw std::runtime_error("drw2b gr_xn overflow guard");
            if (!gm::sym_mtp_eh_concat_dptrs(e->cur_, d_h_ptrs,
                                             static_cast<const float*>(e->d_enorm_.p),
                                             static_cast<const float*>(e->d_hnorm_.p),
                                             e->gr_xn_, e->n_embd_, e->hc_, tot_m, e->rms_eps_, e->st_)) {
                throw std::runtime_error("drw2b eh_concat failed");
            }
            e->lin(e->d_proj_, e->gr_xn_, e->r_, tot_m * e->hc_);
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, tot_m);
        e->rows_of_ = all_rows;
        e->n_rows_of_ = tot_m;
        bool any_sparse = false;
        if (!herd_q4_drw2b_prep_all(e, il, hit_n, sub_m, &any_sparse)) {
            throw std::runtime_error("drw2b prep_all failed");
        }
        e->at_ = sg.at + 2 * hit_n;
        e->r_ = sg.r + size_t(hit_n) * dh;
        e->xn_ = sg.xn + size_t(hit_n) * e_row;
        e->gr_inj_attn_ = sg.inj + size_t(hit_n) * size_t(e->hc_);
        e->q_ = sg.q + size_t(hit_n) * hq;
        e->qg_ = sg.qg + size_t(hit_n) * 2u * hq;
        e->idx_q_ = sg.idx_q + size_t(hit_n) * iq;
        e->rows_of_ = all_rows + hit_n;
        e->n_rows_of_ = sub_m;
        herd_q4_drw2b_attend_sub(e, il, sub_m, any_sparse);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, sub_m);
        e->moe_router(L, sub_m);
        e->moe_shared(L, il, sub_m);
        g_allow_defer_moe_combine = (!e->df2_ && !e->opt_.dump);
        (void)e->moe_card(L, il, sub_m, false, -1, 0, false);
        e->layer_tail(L, il, sub_m);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);
        flush_pending_moe_combine();
        (void)gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, sub_m, d_dst, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr);
        (void)cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}
#endif
"""

REFERENCE_CLEAN_SYM_HPP = r"""
#if defined(__MUSA_BUILD__)
struct SymMtpHPtrs8 { const float* p[8]; };
bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1, const float* const** out_d_ptrs) noexcept;
#else
struct SymMtpHPtrs8 { const float* p[8]; };
inline bool sym_pp_stage_drw2b_hptrs(int, const SymMtpHPtrs8&, int, void*, const float* const**) noexcept { return false; }
#endif
"""

REFERENCE_CLEAN_SYM_HIP = r"""
#if defined(__MUSA_BUILD__)
static bool sym_pp_drw2b_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drw2b_hptrs[sb] || !rt.h_drw2b_hptrs[sb] || !rt.ev_drw2b_hptrs[sb]) {
        const float** dp = nullptr;
        const float** hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, 8u * sizeof(const float*)) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, 8u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            return false;
        }
        rt.d_drw2b_hptrs[sb] = dp;
        rt.h_drw2b_hptrs[sb] = hp;
        rt.ev_drw2b_hptrs[sb] = ev;
        rt.ev_drw2b_hptrs_armed[sb] = false;
    }
    *out_d = rt.d_drw2b_hptrs[sb];
    *out_h = rt.h_drw2b_hptrs[sb];
    return true;
}
void sym_pp_teardown_ref() {
    auto& rt = sym_rt();
    for (int s = 0; s < 2; ++s) {
        if (rt.d_drw2b_hptrs[s]) cudaFree(rt.d_drw2b_hptrs[s]);
        if (rt.h_drw2b_hptrs[s]) cudaFreeHost(rt.h_drw2b_hptrs[s]);
    }
}
bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept {
    if (!st1 || !out_d_ptrs || count < 1 || count > 8 || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_hptrs_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) return false;
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf(sb, &dp, &hp)) return false;
    if (rt.ev_drw2b_hptrs_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_hptrs[sb]) != cudaSuccess) return false;
        rt.ev_drw2b_hptrs_armed[sb] = false;
    }
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    if (cudaMemcpyAsync(dp, hp, size_t(count) * sizeof(const float*), cudaMemcpyHostToDevice, s1) != cudaSuccess) return false;
    if (cudaEventRecord(rt.ev_drw2b_hptrs[sb], s1) != cudaSuccess) {
        rt.drw2b_hptrs_unusable[sb] = true;
        return false;
    }
    rt.ev_drw2b_hptrs_armed[sb] = true;
    *out_d_ptrs = dp;
    return true;
}
bool sym_mtp_eh_concat_dptrs(const float* e, const float* const* d_h_ptrs,
                             const float* w_enorm, const float* w_hnorm,
                             float* eh_in, int n_embd, int hc, int m, float eps, void* stream) noexcept {
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 8 || m * hc > 32) return false;
    sym_mtp_eh_concat_dptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}
#endif
"""

REFERENCE_CLEAN_REPACK_HIP = r"""
#if defined(__MUSA_BUILD__)
bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 8) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;
    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;
    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);
    imma_u8_eh_concat_compact_4096_dptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);
    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}
#endif
"""


# =============================================================================
# Section 7: Unit Tests (R1..R5)
# =============================================================================

class TestWaveX9b2Drw2bAndBlk40Default(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.sym_hpp_src = SYM_PP_HPP.read_text(encoding="utf-8")
        cls.sym_hip_src = SYM_PP_HIP.read_text(encoding="utf-8")
        cls.repack_hip_src = REPACK_HIP.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: Sequence[str], label: str) -> None:
        if errs:
            self.fail(f"{label} failed with {len(errs)} violation(s):\n  - " + "\n  - ".join(errs))

    def test_r1_blk40_u4_default_and_nextn_guard(self) -> None:
        """R1: Live C++20 subprocess verification of musa_upload_as & sym_tp2 across 11 env x 2 hc x 9 tensors."""
        errs = run_r1_upload_as_matrix(self.seams_src, tag="live_r1")
        self._assert_no_errs(errs, "R1_BLK40_U4_DEFAULT_AND_NEXTN_GUARD")

    def test_r2_drw2b_env_fail_closed_and_static_wiring(self) -> None:
        """R2: Process-level HERD_MUSA_DRW2B fail-closed + 8-ptr live C++20 + seams static wiring."""
        errs: List[str] = []
        errs.extend(run_r2_drw2b_env_fail_closed(self.seams_src, tag="live_r2_env"))
        errs.extend(run_r2_8ptr_live_and_static(self.sym_hpp_src, self.sym_hip_src, self.repack_hip_src, tag="live_r2_8ptr"))
        errs.extend(audit_r2_seams_static_wiring(self.seams_src))
        self._assert_no_errs(errs, "R2_DRW2B_ENV_FAIL_CLOSED_AND_STATIC_WIRING")

    def test_r3_drw2b_packed_state_machine_and_no_lost_kv(self) -> None:
        """R3: Live C++20 execution of real musa_sym_pp_bgen_mtp_packed_tiktok across 15 Algorithm G witnesses."""
        errs = run_r3_packed_state_machine_live(self.seams_src, tag="live_r3_packed")
        self._assert_no_errs(errs, "R3_DRW2B_PACKED_STATE_MACHINE_AND_NO_LOST_KV")

    def test_r4_drw2b_wkey_and_ptr_layout_exactness(self) -> None:
        """R4: Live C++20 execution of real sym_pp_draft_rows_and_batch_fused_argmax (17 layout/RAII + 15 guards + 2 adv)."""
        errs = run_r4_drw2b_live_layout_wkey_raii(self.seams_src, tag="live_r4_drw2b")
        self._assert_no_errs(errs, "R4_DRW2B_WKEY_AND_PTR_LAYOUT_EXACTNESS")

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        """R5: Verify all 17 surgical single-fault mutants (M01..M17) are 100% killed by R1..R4."""
        r1_live = not run_r1_upload_as_matrix(self.seams_src, tag="mbase_r1")
        r2_env_live = not run_r2_drw2b_env_fail_closed(self.seams_src, tag="mbase_r2e")
        r2_8ptr_live = not run_r2_8ptr_live_and_static(self.sym_hpp_src, self.sym_hip_src, self.repack_hip_src, tag="mbase_r2p")
        r3_live = not run_r3_packed_state_machine_live(self.seams_src, tag="mbase_r3")
        r4_live = not run_r4_drw2b_live_layout_wkey_raii(self.seams_src, tag="mbase_r4")

        seams_r1 = self.seams_src if r1_live else REFERENCE_CLEAN_SEAMS
        seams_r2 = self.seams_src if r2_env_live else REFERENCE_CLEAN_SEAMS
        hpp_r2 = self.sym_hpp_src if r2_8ptr_live else REFERENCE_CLEAN_SYM_HPP
        hip_r2 = self.sym_hip_src if r2_8ptr_live else REFERENCE_CLEAN_SYM_HIP
        repack_r2 = self.repack_hip_src if r2_8ptr_live else REFERENCE_CLEAN_REPACK_HIP
        seams_r4 = self.seams_src if r4_live else REFERENCE_CLEAN_SEAMS

        # Sanity: clean baseline for any fallback fixture MUST pass before mutating
        if not r1_live:
            self._assert_no_errs(run_r1_upload_as_matrix(seams_r1, tag="fbase_r1"), "fixture R1")
        if not r2_env_live:
            self._assert_no_errs(run_r2_drw2b_env_fail_closed(seams_r2, tag="fbase_r2e"), "fixture R2 env")
        if not r2_8ptr_live:
            self._assert_no_errs(run_r2_8ptr_live_and_static(hpp_r2, hip_r2, repack_r2, tag="fbase_r2p"), "fixture R2 8ptr")
        if not r4_live:
            self._assert_no_errs(run_r4_drw2b_live_layout_wkey_raii(seams_r4, tag="fbase_r4"), "fixture R4")

        def sub_once(src: str, pat: str, repl: str, name: str) -> str:
            out, n = re.subn(pat, repl, src, count=1)
            self.assertEqual(n, 1, f"Mutant {name} failed to apply (pattern not found once): {pat!r}")
            return out

        def mutate_in_func(src: str, fname: str, pat: str, repl: str, name: str) -> str:
            fn = extract_function(src, fname, required=True)
            assert fn is not None
            new_full, n = re.subn(pat, repl, fn.full, count=1)
            self.assertEqual(n, 1, f"Mutant {name} failed inside `{fname}`: {pat!r}")
            return src[: fn.start] + new_full + src[fn.end :]

        survived: List[str] = []

        # M01: musa_upload_as accidentally crushes nextn.eh_proj to U4 by default
        m01 = mutate_in_func(
            seams_r1, "musa_upload_as",
            r"else\s+if\s*\(\s*is_nextn\s*&&\s*draft_dense_u8_on\s*\)\s*use_u4\s*=\s*false\s*;",
            "else if (is_nextn && !draft_dense_u8_on) use_u4 = false;",
            "M01_crush_nextn_eh",
        )
        if not run_r1_upload_as_matrix(m01, tag="mut_m01"):
            survived.append("M01_crush_nextn_eh")

        # M02: HERD_MUSA_DRAFT_BLK40_U4=0 fails to roll back to mode 1 (stays U4)
        m02 = mutate_in_func(
            seams_r1, "musa_upload_as",
            r"if\s*\([^\n]*HERD_MUSA_DRAFT_BLK40_U4[^\n]*v\s*\[\s*0\s*\]\s*==\s*'0'[^\n]*\)\s*return\s+1\s*;"
            r"|if\s*\(\s*v\s*\[\s*0\s*\]\s*==\s*'0'[^\n]*\)\s*return\s+1\s*;",
            "if (const char* v = std::getenv(\"HERD_MUSA_DRAFT_BLK40_U4\"); v && v[0] == '0' && v[1] == '\\0') return 2;",
            "M02_blk40_u4_0_no_rollback",
        )
        if not run_r1_upload_as_matrix(m02, tag="mut_m02"):
            survived.append("M02_blk40_u4_0_no_rollback")

        # M03: HERD_MUSA_DRW2B invalid value silently returns false instead of abort()
        m03 = mutate_in_func(
            seams_r2, "musa_drw2b_enabled",
            r"std::abort\s*\(\s*\)\s*;",
            "return false;",
            "M03_drw2b_env_no_abort",
        )
        if not run_r2_drw2b_env_fail_closed(m03, tag="mut_m03"):
            survived.append("M03_drw2b_env_no_abort")

        # M04, M05, M10: live packed_tiktok state-machine mutants (mutates real seams.cpp directly!)
        if r3_live:
            pfn = extract_function(self.seams_src, "musa_sym_pp_bgen_mtp_packed_tiktok", required=True)
            assert pfn is not None
            # M04: DRW2B failure forgets to flush pending DRWB -> LOST HIT KV!
            m_flush = re.search(r"auto\s+flush_pending_drwb\s*=\s*\[&\]\s*\([^)]*\)\s*\{", pfn.body)
            self.assertIsNotNone(m_flush, "M04 expected flush_pending_drwb lambda in packed_tiktok")
            assert m_flush is not None
            m04_body = pfn.body[: m_flush.end()] + "\n        if (p) { p->deferred = false; p->hit_n = 0; } return;\n" + pfn.body[m_flush.end() :]
            m04_src = self.seams_src[: pfn.start] + pfn.header + "{" + m04_body + "}" + self.seams_src[pfn.end :]
            if not run_r3_packed_state_machine_live(m04_src, tag="mut_m04"):
                survived.append("M04_drw2b_fail_lost_kv")

            # M05: DRW2B succeeds AND eager DRWB ALSO ran -> DUPLICATE HIT KV!
            m_drw2b_call = re.search(r"sym_pp_draft_rows_and_batch_fused_argmax\s*\(", pfn.body)
            self.assertIsNotNone(m_drw2b_call, "M05 requires DRW2B call in packed_tiktok")
            assert m_drw2b_call is not None
            m_drw2b_ret = re.search(r"prof\.record_draft\s*\(\s*bp::Draft::drw2\s*\)\s*;", pfn.body[m_drw2b_call.start() :])
            self.assertIsNotNone(m_drw2b_ret, "M05 expected prof.record_draft(bp::Draft::drw2) after DRW2B")
            assert m_drw2b_ret is not None
            ins = m_drw2b_call.start() + m_drw2b_ret.end()
            dup_code = (
                "\n                { int _dup_s[1] = {sub_seqs[0]}; int32_t _dup_t[1] = {777}; "
                "seq_pos_ref(e1, _dup_s[0]) -= 2; "
                "(void)prof.gpu(bp::Gpu::dr, [&]{ return sym_pp_draft_rows_batch(q4_1, _dup_s, _dup_t, 1, true); }); "
                "seq_pos_ref(e1, _dup_s[0]) += 2; }\n"
            )
            m05_body = pfn.body[:ins] + dup_code + pfn.body[ins:]
            m05_src = self.seams_src[: pfn.start] + pfn.header + "{" + m05_body + "}" + self.seams_src[pfn.end :]
            if not run_r3_packed_state_machine_live(m05_src, tag="mut_m05"):
                survived.append("M05_drw2b_duplicate_drwb_kv")

            # M10: DRWB call unwrapped from prof.gpu(bp::Gpu::dr, ...) -> caught by R2 static AND R3 live!
            drwb_matches = list(re.finditer(r"sym_pp_draft_rows_batch\s*\(", pfn.body))
            self.assertGreaterEqual(len(drwb_matches), 1)
            first_m = drwb_matches[0]
            ctx_start = max(0, first_m.start() - 160)
            m_prof = re.search(r"prof\.gpu\s*\(\s*bp::Gpu::dr\s*,", pfn.body[ctx_start : first_m.start()])
            self.assertIsNotNone(m_prof, "M10 expected prof.gpu(bp::Gpu::dr, ...) around DRWB")
            assert m_prof is not None
            abs_p = ctx_start + m_prof.start()
            m10_body = pfn.body[:abs_p] + "prof.gpu(bp::Gpu::st1," + pfn.body[abs_p + len(m_prof.group(0)) :]
            m10_src = self.seams_src[: pfn.start] + pfn.header + "{" + m10_body + "}" + self.seams_src[pfn.end :]
            if not audit_r2_seams_static_wiring(m10_src) and not run_r3_packed_state_machine_live(m10_src, tag="mut_m10"):
                survived.append("M10_drwb_unwrapped_gpu_dr")

        # M06: DRW2B hit row writes wrong position (+2 instead of hit_pos = pos_old+1)
        m06 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"(all_pos\s*\[\s*\w+\s*\]\s*=\s*)([^;]+);",
            r"\1(\2) + 2;",
            "M06_drw2b_wrong_hit_pos",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m06, tag="mut_m06"):
            survived.append("M06_drw2b_wrong_hit_pos")

        # M07: DRW2B RAII forgets to restore e->idx_q_
        drw2b_f = extract_function(seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax", required=True)
        assert drw2b_f is not None
        m_dtor = re.search(r"~\w+\s*\(\s*\)\s*\{[^}]*idx_q_[^}]*\}", drw2b_f.full)
        self.assertIsNotNone(m_dtor, "DRW2B missing RAII shift guard destructor restoring idx_q_")
        assert m_dtor is not None
        dtor_txt = m_dtor.group(0)
        m07_dtor = sub_once(dtor_txt, r"\w+->idx_q_\s*=\s*[^;]+;", "/* M07 dropped idx_q_ */", "M07_dtor_idx_q")
        m07 = seams_r4[: drw2b_f.start] + drw2b_f.full[: m_dtor.start()] + m07_dtor + drw2b_f.full[m_dtor.end() :] + seams_r4[drw2b_f.end :]
        if not run_r4_drw2b_live_layout_wkey_raii(m07, tag="mut_m07"):
            survived.append("M07_raii_drop_idx_q")

        # M08: DRW2B RAII forgets to restore e->gr_inj_attn_
        m08_dtor = sub_once(dtor_txt, r"\w+->gr_inj_attn_\s*=\s*[^;]+;", "/* M08 dropped gr_inj_attn_ */", "M08_dtor_inj")
        m08 = seams_r4[: drw2b_f.start] + drw2b_f.full[: m_dtor.start()] + m08_dtor + drw2b_f.full[m_dtor.end() :] + seams_r4[drw2b_f.end :]
        if not run_r4_drw2b_live_layout_wkey_raii(m08, tag="mut_m08"):
            survived.append("M08_raii_drop_gr_inj_attn")

        # M09: imma_u8_eh_concat_compact_4096_dptrs still caps rows > 4 (breaks B=8 DRW2B!)
        m09 = mutate_in_func(
            repack_r2, "imma_u8_eh_concat_compact_4096_dptrs",
            r"\brows\s*>\s*8\b",
            "rows > 4",
            "M09_repack_rows_cap_4",
        )
        if not run_r2_8ptr_live_and_static(hpp_r2, hip_r2, m09, tag="mut_m09"):
            survived.append("M09_repack_rows_cap_4")

        # M11: DRW2B wkey omits all_rows[i].seq -> distinct hit subsets collide on same cached graph!
        m11 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"wkey\.push_back\s*\(\s*all_rows\s*\[\s*\w+\s*\]\.seq\s*\)\s*;",
            "wkey.push_back(0); /* M11 dropped row seq */",
            "M11_wkey_drop_hit_seqs",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m11, tag="mut_m11"):
            survived.append("M11_wkey_drop_hit_seqs")

        # M12: DRW2B hit slot h_ptrs reads hn + 2*dh instead of hn + 1*dh!
        m12 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"(h_ptrs\w*\.p\s*\[\s*\w+\s*\]\s*=\s*\w+\s*\+\s*)(?:1u?\s*\*\s*)?dh\s*;",
            r"\1 2u * dh;",
            "M12_hit_hptr_2dh",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m12, tag="mut_m12"):
            survived.append("M12_hit_hptr_2dh")

        # M13: DRW2B drops tot_m > e->buf_rows_ OOB guard!
        m13 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"\btot_m\s*>\s*e->buf_rows_",
            "false",
            "M13_drop_buf_rows_guard",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m13, tag="mut_m13"):
            survived.append("M13_drop_buf_rows_guard")

        # M14: sym_pp_stage_drw2b_hptrs allows count > 8 (OOB write to 8-ptr pinned/dev table!)
        m14 = mutate_in_func(
            hip_r2, "sym_pp_stage_drw2b_hptrs",
            r"\bcount\s*>\s*8\b",
            "count > 16",
            "M14_stage_hptrs_oob_count",
        )
        if not run_r2_8ptr_live_and_static(hpp_r2, m14, repack_r2, tag="mut_m14"):
            survived.append("M14_stage_hptrs_oob_count")

        # M15: DRW2B wkey accidentally encodes sub_hn_offs -> causes graph-key blowup!
        m15 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"(wkey\.push_back\s*\(\s*0x44523242\s*\)\s*;)",
            r"\1 wkey.push_back(sub_hn_offs ? sub_hn_offs[0] : -1);",
            "M15_wkey_hn_off_bloat",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m15, tag="mut_m15"):
            survived.append("M15_wkey_hn_off_bloat")

        # M16: DRW2B disables gr_xn_fits capacity check (allows tot_m > buf_rows_/2 OOB write into e->gr_xn_!)
        m16 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"const\s+bool\s+gr_xn_fits\s*=\s*[^;]+;",
            "const bool gr_xn_fits = true; /* M16 dropped gr_xn_fits OOB guard */",
            "M16_drop_gr_xn_oob_guard",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m16, tag="mut_m16"):
            survived.append("M16_drop_gr_xn_oob_guard")

        # M17: DRW2B silently ignores cudaEventRecord failure on h_drw2b_emb (leaves armed=false & returns true!)
        m17 = mutate_in_func(
            seams_r4, "sym_pp_draft_rows_and_batch_fused_argmax",
            r"if\s*\(\s*cudaEventRecord\s*\(([^;]+?)\)\s*!=\s*cudaSuccess\s*\)\s*\{[^}]*\}\s*([A-Za-z_]\w*(?:\[[^\]]+\])+)\s*=\s*true\s*;",
            r"if (cudaEventRecord(\1) == cudaSuccess) { \2 = true; }",
            "M17_ignore_emb_event_record_fail",
        )
        if not run_r4_drw2b_live_layout_wkey_raii(m17, tag="mut_m17"):
            survived.append("M17_ignore_emb_event_record_fail")

        if survived:
            self.fail(
                f"R5_MUTANTS_SURVIVED (live={{r1:{r1_live},r2e:{r2_env_live},r2p:{r2_8ptr_live},r3:{r3_live},r4:{r4_live}}}): "
                f"{len(survived)} mutant(s) escaped detection: {survived}"
            )


if __name__ == "__main__":
    unittest.main()
