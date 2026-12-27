#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R4:
  - R1: GDN O-07 30-layer fusion & skip_wo_q8 full-stack unlock (leapquant-v3 <-> grouped-moe)
  - R2: INLINE_TOP8 parity_rank fusion (eliminating 40x standalone musa_route_top8 launches
        per token in Sym-TP2 single-stream decode) + strict Poka-Yoke guards + IEEE-754 oracle
  - R3: Reverting negative-ROI `#pragma unroll 1` in imma_repack.hip exec_c64_fw256_tile_2048
  - R4: Canonical golden 0-FP verification + 20-mutant single-fault adversarial kill matrix

Ordered Requirements (N = 4, preserving precedence):
  1. R1_GDN_O07_FULL_STACK_UNLOCK
       - 4-mode preprocessor balance across gdn_leap_gpu.hpp, gdn_leap.hip, seams_qwen4.cpp.
       - HIP modes expose the 4 shared APIs (conv_epilogue_allowed returns true without
         referencing MUSA mega/split_v; state_only_{rN,r1,seqs4}) AND their callee kernels
         & carriers (SeqBatch4, pack_seq_batch4, head32_512_musa_kernel, seqs4_musa_kernel).
       - seams_qwen4.cpp under HIP_CXX_HOST exposes <dlfcn.h>, 5 weak C-ABI symbols,
         musa_gdn_skip_wo_q8 across all 5 raw_fp16 paths, single-seq (n in 1..4) and
         multi-seq (seqs4) O-07 paths, forces use_ph128=false, and leaks 0 MUSA-only symbols.
       - Cross-module E2E closure: grouped-moe/src/seams.cpp exports all 5 extern "C" symbols
         under HIP_CXX_HOST so leapquant-v3 weak references never silently resolve to nullptr.
  2. R2_INLINE_TOP8_PARITY_AND_POKA_YOKE
       - ImmaU4InlineRoute trailing member is `int parity_rank = -1;`.
       - imma_u4_moe_decode_gu_sk2_256_kernel accepts `int parity_rank = -1`; in BOTH
         HIP_DEVICE and MUSA_DEVICE INLINE_TOP8 blocks:
           * parity filtering happens STRICTLY AFTER global softmax denom (`6.103515625e-5f`),
           * non-local slots write d_ids=-1, d_wts=0.0f AND mask s_eid=-1,
           * d_ids/d_wts writes (b32==0 && slot==0) execute BEFORE `if (s_eid < 0) return;`
             so a non-local slot 0 NEVER suppresses writing the other 7 slots!
       - imma_u4_moe_decode Poka-Yoke: when `do_inline_route && inline_route->parity_rank >= 0`,
         forbid U3, n != 1 (dedup / zero_bar), micro_mega, and !use_sk2_gu; pass parity_rank
         (or bound local) as the final arg of both `gu_sk2_256<true,true>` and `<false,true>`.
       - seams.cpp moe_card: `can_inline_route` under `split_parity_active` requires
         `rows == 1 && !u4e->is_u3`; `can_down_combine` retains `!split_parity_active`;
         `inl_rt` passes rank (-1 single-card); `!ok` fallback passes parity_rank to
         `musa_route_top8` AND applies `sym_tp2_filter_parity_ids` after `e->route_card`.
       - IEEE-754 hardware oracle verifies 7 n_expert x 8 adversarial distributions x 3 ranks
         including slot0-nonlocal witness & softmax-floor underflow.
  3. R3_REPACK_UNROLL_RESTORED
       - exec_c64_fw256_tile_2048 under HIP_DEVICE MUST NOT contain `#pragma unroll 1`,
         while retaining k128/k64 double-buffered loops and MUSA 0-regression.
  4. R4_ADVERSARIAL_MUTANT_KILL_MATRIX
       - 0 false positives on canonical golden fixtures (covering both inline & local-var
         styles); 20/20 targeted single-fault mutants killed by exact rule prefix.

Algorithm G Coordinate Axes:
  - Build mode axis : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - GDN O-07 axis   : {single n=1..4, multi seqs4, non-O07 raw_fp16} x {HIP, MUSA} x {caller, exporter}
  - Routing axis    : n_expert {8, 9, 32, 33, 128, 255, 256} x 8 adversarial dists x parity_rank {-1, 0, 1}
  - Poka-Yoke axis  : split_parity {0, 1} x rows {1, 2, 4, 8} x is_u3 {0, 1} x {micro_mega, zero_bar, dedup, sk2}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r4_gdn_o07_and_inline_parity_test.py -v
"""

from __future__ import annotations

import math
import re
import struct
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
LEAP_DIR = REPO_ROOT / "features" / "leapquant-v3"
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"

HDR_GDN_GPU = LEAP_DIR / "include" / "leapquant" / "gdn_leap_gpu.hpp"
SRC_GDN_HIP = LEAP_DIR / "src" / "gdn_leap.hip"
SRC_GDN_SEAMS = LEAP_DIR / "src" / "seams_qwen4.cpp"

HDR_U4_EXP = GM_SRC / "imma_u4_experts.hpp"
SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_REPACK = GM_SRC / "imma_repack.hip"
SRC_GM_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_GDN_O07_FULL_STACK_UNLOCK",
    "R2_INLINE_TOP8_PARITY_AND_POKA_YOKE",
    "R3_REPACK_UNROLL_RESTORED",
    "R4_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

GDN_SHARED_API: Tuple[str, ...] = (
    "leap_q4_gdn_raw_fp16_conv_epilogue_allowed",
    "leap_q4_gdn_raw_fp16_state_only_rN",
    "leap_q4_gdn_raw_fp16_state_only_r1",
    "leap_q4_gdn_raw_fp16_state_only_seqs4",
)

GDN_REQUIRED_HIP_DEVICE_CALLEES: Tuple[str, ...] = (
    "pack_seq_batch4",
    "leap_q4_gdn_raw_fp16_head32_512_musa_kernel",
    "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel",
)

GDN_WEAK_C_ABI_EXPORTS: Tuple[str, ...] = (
    "herd_imma_has_u4_dense",
    "herd_imma_gdn_mixed2_conv_gates_r1",
    "herd_imma_gdn_mixed2_conv_gates_r2",
    "herd_imma_gdn_mixed2_conv_gates_rN",
    "herd_imma_gdn_mixed2_conv_gates_seqs4",
)

GDN_MUSA_ONLY_GPU_API: Tuple[str, ...] = (
    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
    "leap_q4_ple_conv_res_seqs4_dparity",
    "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
    "leap_gdn_raw_fp16_prewarm_barrier",
)

GDN_SEAMS_MUSA_ONLY_SYMS: Tuple[str, ...] = (
    "musa_gdn_vsplit_wo_mode",
    "musa_gdn_vsplit_gate_in_splitv_enabled",
    "herd_imma_has_u4_gdn_scale_wo",
    "herd_imma_u4_dense_gdn_scale_decode",
    "herd_imma_u4_dense_gdn_scale_gate_decode",
    "musa_wo_perhead128_enabled",
    "herd_imma_packed_dparity_ptr",
    "herd_imma_rec_state_banks",
    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
    "leap_q4_ple_conv_res_seqs4_dparity",
    "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
    "leap_gdn_raw_fp16_prewarm_barrier",
    "g_q4_rec_pingpong_ready",
)


# ---------------------------------------------------------------------------
# Comment Stripper, Preprocessor Evaluator & C++ Syntax Helpers
# ---------------------------------------------------------------------------

def strip_comments_preserve_lines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    quote = ""
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == quote:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            in_str = True
            quote = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(r"//.*$", "", expr).strip()
    s = re.sub(r"/\*.*?\*/", "", s).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_branches(src: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Expand #if/#ifdef/#ifndef/#elif/#else/#endif with active #define/#undef tracking."""
    macros = dict(base_macros)
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    errors: List[str] = []
    stack: List[Tuple[bool, bool, bool, int]] = []

    i, n_lines = 0, len(lines)
    while i < n_lines:
        raw = lines[i]
        ln = i + 1
        stripped = raw.lstrip()
        if not stripped.startswith("#"):
            active = stack[-1][2] if stack else True
            out.append(raw if active else "\n")
            i += 1
            continue

        directive = stripped
        end_i = i
        while directive.rstrip("\r\n").endswith("\\") and end_i + 1 < n_lines:
            end_i += 1
            directive = directive.rstrip("\r\n")[:-1] + " " + lines[end_i].lstrip()

        m_dir = re.match(r"^#\s*([A-Za-z_]+)\b(.*)$", directive.strip())
        if not m_dir:
            active = stack[-1][2] if stack else True
            for k in range(i, end_i + 1):
                out.append(lines[k] if active else "\n")
            i = end_i + 1
            continue

        kw, rest = m_dir.group(1), m_dir.group(2).strip()
        parent_active = stack[-1][2] if stack else True

        if kw == "if":
            cond = _eval_pp_expr(rest, macros) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond, ln))
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "ifdef":
            name = rest.split()[0] if rest else ""
            cond = (name in macros) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond, ln))
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "ifndef":
            name = rest.split()[0] if rest else ""
            cond = (name not in macros) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond, ln))
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "elif":
            if not stack:
                errors.append(f"unmatched #elif at line {ln}")
            else:
                p_act, taken, _, open_ln = stack.pop()
                cond = (not taken) and _eval_pp_expr(rest, macros) if p_act else False
                stack.append((p_act, taken or cond, p_act and cond, open_ln))
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "else":
            if not stack:
                errors.append(f"unmatched #else at line {ln}")
            else:
                p_act, taken, _, open_ln = stack.pop()
                stack.append((p_act, True, p_act and (not taken), open_ln))
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "endif":
            if not stack:
                errors.append(f"unmatched #endif at line {ln}")
            else:
                stack.pop()
            out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "define":
            if parent_active:
                md = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", rest)
                if md and "(" not in md.group(1):
                    val_s = re.sub(r"/\*.*?\*/", "", re.sub(r"//.*$", "", (md.group(2) or "1"))).strip()
                    macros[md.group(1)] = int(re.sub(r"[uUlL]+$", "", val_s)) if re.fullmatch(r"\d+[uUlL]*", val_s) else 1
                out.extend(lines[k] for k in range(i, end_i + 1))
            else:
                out.extend("\n" for _ in range(i, end_i + 1))
        elif kw == "undef":
            if parent_active:
                macros.pop(rest.split()[0] if rest else "", None)
                out.extend(lines[k] for k in range(i, end_i + 1))
            else:
                out.extend("\n" for _ in range(i, end_i + 1))
        else:
            out.extend(lines[k] if parent_active else "\n" for k in range(i, end_i + 1))

        i = end_i + 1

    for _, _, _, open_ln in stack:
        errors.append(f"unclosed #if opened at line {open_ln}")
    return "".join(out), errors


def extract_balanced(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> Optional[str]:
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != open_ch:
        return None
    depth = 0
    i, n = open_idx, len(text)
    in_str, quote = False, ""
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == quote:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            in_str, quote = True, c
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx : i + 1]
        i += 1
    return None


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_s = 0
    in_str, quote = False, ""
    i, n = 0, len(arg_str)
    while i < n:
        c = arg_str[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                cur.append(arg_str[i + 1])
                i += 2
                continue
            if c == quote:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            in_str, quote = True, c
            cur.append(c)
        elif c == "(":
            depth_p += 1
            cur.append(c)
        elif c == ")":
            depth_p = max(0, depth_p - 1)
            cur.append(c)
        elif c == "{":
            depth_b += 1
            cur.append(c)
        elif c == "}":
            depth_b = max(0, depth_b - 1)
            cur.append(c)
        elif c == "[":
            depth_s += 1
            cur.append(c)
        elif c == "]":
            depth_s = max(0, depth_s - 1)
            cur.append(c)
        elif c == "," and depth_p == 0 and depth_b == 0 and depth_s == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def extract_function_def(src: str, func_name: str) -> Optional[str]:
    clean = strip_comments_preserve_lines(src)
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean):
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start : m.start()]
        prefix_clean = re.sub(r"__attribute__\s*\(\([^)]*\)\)", "", prefix)
        prefix_clean = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", prefix_clean)
        prefix_no_scope = prefix_clean.replace("::", "")
        if any(tok in prefix_no_scope for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
            continue
        params = extract_balanced(clean, m.end() - 1, "(", ")")
        if params is None:
            continue
        k = m.end() - 1 + len(params)
        while k < len(clean) and clean[k] in " \t\r\n":
            k += 1
        mt = re.match(r"^(?:(?:const|noexcept|override|final)\s*)*\{", clean[k : k + 64])
        if not mt:
            continue
        brace_idx = k + mt.end() - 1
        body = extract_balanced(clean, brace_idx, "{", "}")
        if body is not None:
            return clean[line_start : brace_idx] + body
    return None


def extract_struct_def(src: str, struct_name: str) -> Optional[str]:
    clean = strip_comments_preserve_lines(src)
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", clean)
    if not m:
        return None
    body = extract_balanced(clean, m.end() - 1, "{", "}")
    return (clean[m.start() : m.end() - 1] + body) if body else None


def extract_if_constexpr_block(func_src: str, cond_ident: str) -> Optional[str]:
    m = re.search(rf"if\s+constexpr\s*\(\s*{re.escape(cond_ident)}\s*\)\s*\{{", func_src)
    if not m:
        return None
    body = extract_balanced(func_src, m.end() - 1, "{", "}")
    return body[1:-1] if body else None


# ---------------------------------------------------------------------------
# Auditors for R1, R2, R3 (pure functions — identical logic on real repo & mutants)
# ---------------------------------------------------------------------------

def audit_r1_gdn_o07(
    hpp_text: str,
    hip_text: str,
    seams_q4_text: str,
    gm_seams_text: Optional[str] = None,
) -> List[str]:
    errs: List[str] = []

    exp_hpp: Dict[str, str] = {}
    exp_hip: Dict[str, str] = {}
    exp_q4: Dict[str, str] = {}
    exp_gm: Dict[str, str] = {}
    files: List[Tuple[str, str, Dict[str, str]]] = [
        ("gdn_leap_gpu.hpp", hpp_text, exp_hpp),
        ("gdn_leap.hip", hip_text, exp_hip),
        ("seams_qwen4.cpp", seams_q4_text, exp_q4),
    ]
    if gm_seams_text is not None:
        files.append(("grouped-moe/seams.cpp", gm_seams_text, exp_gm))

    for mode, macros in MODES.items():
        for tag, txt, store in files:
            out, pe = preprocess_branches(txt, macros)
            store[mode] = strip_comments_preserve_lines(out)
            if pe:
                errs.append(f"R1_PP_IMBALANCE[{tag}:{mode}]: {pe}")

    # 1. gdn_leap_gpu.hpp HIP exposure, MUSA isolation, and MUSA preservation
    for mode in ("HIP_DEVICE", "HIP_CXX_HOST"):
        h = exp_hpp[mode]
        for sym in GDN_SHARED_API:
            if not re.search(rf"\b{re.escape(sym)}\s*\(", h):
                errs.append(f"R1_HPP_MISSING_HIP_DECL[{mode}:{sym}]: missing declaration under {mode}")
        for musa_sym in GDN_MUSA_ONLY_GPU_API:
            if re.search(rf"\b{re.escape(musa_sym)}\b", h):
                errs.append(f"R1_HPP_MUSA_LEAK[{mode}:{musa_sym}]: MUSA-only symbol leaked into {mode}")

    for sym in GDN_SHARED_API + GDN_MUSA_ONLY_GPU_API:
        if not re.search(rf"\b{re.escape(sym)}\s*\(", exp_hpp["MUSA_DEVICE"]):
            errs.append(f"R1_HPP_MUSA_REGRESSION[{sym}]: lost declaration under MUSA_DEVICE")

    # 2. gdn_leap.hip HIP definitions, callee kernel closure, clean conv_epilogue_allowed(), MUSA preservation
    hip_dev = exp_hip["HIP_DEVICE"]
    musa_dev = exp_hip["MUSA_DEVICE"]
    for sym in GDN_SHARED_API:
        if not extract_function_def(hip_dev, sym):
            errs.append(f"R1_HIP_MISSING_DEF[{sym}]: missing definition in gdn_leap.hip under HIP_DEVICE")
    if not extract_struct_def(hip_dev, "SeqBatch4"):
        errs.append("R1_HIP_MISSING_CALLEE[SeqBatch4]: struct SeqBatch4 missing under HIP_DEVICE")
    for callee in GDN_REQUIRED_HIP_DEVICE_CALLEES:
        if not extract_function_def(hip_dev, callee):
            errs.append(f"R1_HIP_MISSING_CALLEE[{callee}]: callee kernel/helper missing under HIP_DEVICE")

    fn_allow_hip = extract_function_def(hip_dev, "leap_q4_gdn_raw_fp16_conv_epilogue_allowed")
    if fn_allow_hip:
        if "return true" not in fn_allow_hip:
            errs.append("R1_HIP_ALLOW_NOT_TRUE: HIP conv_epilogue_allowed() must return true")
        for bad in ("musa_gdn_mega_fused_enabled", "musa_gdn_split_v_mode"):
            if bad in fn_allow_hip:
                errs.append(f"R1_HIP_ALLOW_MUSA_LEAK[{bad}]: HIP conv_epilogue_allowed references MUSA-only {bad}")
    fn_allow_musa = extract_function_def(musa_dev, "leap_q4_gdn_raw_fp16_conv_epilogue_allowed")
    if not fn_allow_musa or "musa_gdn_mega_fused_enabled" not in fn_allow_musa or "musa_gdn_split_v_mode" not in fn_allow_musa:
        errs.append("R1_HIP_ALLOW_MUSA_REGRESSION: MUSA conv_epilogue_allowed lost mega/split_v check")

    for bad_def in (
        "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
        "musa_gdn_mega_fused_enabled",
        "musa_gdn_split_v_mode",
    ):
        if re.search(rf"\b{re.escape(bad_def)}\b", hip_dev):
            errs.append(f"R1_HIP_MUSA_LEAK[{bad_def}]: MUSA-only {bad_def} leaked into gdn_leap.hip under HIP_DEVICE")

    for sym in GDN_SHARED_API + (
        "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
    ):
        if not extract_function_def(musa_dev, sym):
            errs.append(f"R1_HIP_MUSA_REGRESSION[{sym}]: lost definition in gdn_leap.hip under MUSA_DEVICE")

    # 3. seams_qwen4.cpp HIP O-07 wiring + 5x skip_wo_q8 + use_ph128=false + 0 MUSA leakage
    sh = exp_q4["HIP_CXX_HOST"]
    sm = exp_q4["MUSA_DEVICE"]
    if "<dlfcn.h>" not in sh:
        errs.append("R1_SEAMS_Q4_NO_DLFCN: seams_qwen4.cpp must include <dlfcn.h> under HIP_CXX_HOST")
    for req_weak in GDN_WEAK_C_ABI_EXPORTS:
        if not re.search(rf"\b{re.escape(req_weak)}\b", sh):
            errs.append(f"R1_SEAMS_Q4_MISSING_WEAK[{req_weak}]: missing weak C ABI symbol under HIP_CXX_HOST")
    for req_helper in ("musa_gdn_skip_wo_q8", "musa_gdn_fuse_conv_epilogue_enabled"):
        if not extract_function_def(sh, req_helper):
            errs.append(f"R1_SEAMS_Q4_MISSING_HELPER[{req_helper}]: missing helper under HIP_CXX_HOST")

    fn_gdn_hip = extract_function_def(sh, "gdn")
    if not fn_gdn_hip:
        errs.append("R1_SEAMS_Q4_NO_GDN_FN: gdn() not found in seams_qwen4.cpp under HIP_CXX_HOST")
    else:
        for req_call, rule in (
            ("herd_imma_gdn_mixed2_conv_gates_r1", "R1_SEAMS_Q4_NO_O07_R1"),
            ("herd_imma_gdn_mixed2_conv_gates_r2", "R1_SEAMS_Q4_NO_O07_R2"),
            ("herd_imma_gdn_mixed2_conv_gates_rN", "R1_SEAMS_Q4_NO_O07_RN"),
            ("leap_q4_gdn_raw_fp16_state_only_r1", "R1_SEAMS_Q4_NO_STATE_R1"),
            ("leap_q4_gdn_raw_fp16_state_only_rN", "R1_SEAMS_Q4_NO_STATE_RN"),
            ("herd_imma_gdn_mixed2_conv_gates_seqs4", "R1_SEAMS_Q4_NO_O07_SEQS4"),
            ("leap_q4_gdn_raw_fp16_state_only_seqs4", "R1_SEAMS_Q4_NO_STATE_SEQS4"),
        ):
            if req_call not in fn_gdn_hip:
                errs.append(f"{rule}: gdn() under HIP_CXX_HOST does not invoke {req_call}")
        skip_calls = len(re.findall(r"\bmusa_gdn_skip_wo_q8\s*\(", fn_gdn_hip))
        if skip_calls < 5:
            errs.append(
                f"R1_SEAMS_Q4_SKIP_WO_Q8_INCOMPLETE: gdn() under HIP_CXX_HOST calls musa_gdn_skip_wo_q8 "
                f"only {skip_calls} time(s) (expected >= 5: single O-07, decode_fused, seqs4 O-07, step_seqs, step)"
            )
        # Ensure use_ph128 is strictly false under HIP (never nulls out e->gated_)
        if re.search(r"use_ph128\s*=\s*true\b", fn_gdn_hip):
            errs.append("R1_SEAMS_Q4_PH128_ENABLED_HIP: use_ph128 must stay false under HIP_CXX_HOST")

    for forbidden in GDN_SEAMS_MUSA_ONLY_SYMS:
        if re.search(rf"\b{re.escape(forbidden)}\b", sh):
            errs.append(f"R1_SEAMS_Q4_MUSA_LEAK[{forbidden}]: MUSA-only {forbidden} leaked into seams_qwen4.cpp under HIP_CXX_HOST")

    for keep_musa in (
        "musa_gdn_vsplit_wo_mode",
        "musa_wo_perhead128_enabled",
        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
        "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
    ):
        if keep_musa not in sm:
            errs.append(f"R1_SEAMS_Q4_MUSA_REGRESSION[{keep_musa}]: lost MUSA path {keep_musa}")

    # 4. Cross-module E2E closure: grouped-moe/src/seams.cpp MUST export all 5 weak-linked C ABI symbols in HIP
    if gm_seams_text is not None:
        gm_hip = exp_gm["HIP_CXX_HOST"]
        for exp_sym in GDN_WEAK_C_ABI_EXPORTS:
            if not extract_function_def(gm_hip, exp_sym):
                errs.append(
                    f"R1_GM_SEAMS_MISSING_HIP_EXPORT[{exp_sym}]: grouped-moe/src/seams.cpp does not export "
                    f"{exp_sym} under HIP_CXX_HOST (leapquant-v3 weak link would silently resolve to nullptr!)"
                )

    return errs


def _collect_parity_aliases(fn_dec: str) -> Tuple[Set[str], Set[str]]:
    """Collect local bool aliases for `parity_rank >= 0` and local int aliases for `inline_route->parity_rank`."""
    bool_vars: Set[str] = set()
    int_vars: Set[str] = set()
    for m in re.finditer(r"\b(?:const\s+)?bool\s+([A-Za-z_][A-Za-z0-9_]*)\s*=([^;]+);", fn_dec, re.DOTALL):
        if re.search(r"inline_route\s*->\s*parity_rank\s*>=\s*0", m.group(2)):
            bool_vars.add(m.group(1))
    for m in re.finditer(r"\b(?:const\s+)?int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=([^;]+);", fn_dec, re.DOTALL):
        if re.search(r"inline_route\s*->\s*parity_rank\b", m.group(2)):
            int_vars.add(m.group(1))
    return bool_vars, int_vars


def _expr_references_negated_parity(expr: str, bool_vars: Set[str]) -> bool:
    if re.search(r"parity_rank\s*<\s*0", expr):
        return True
    for v in bool_vars:
        if re.search(rf"!\s*\(?\s*{re.escape(v)}\b", expr):
            return True
    return False


def _expr_references_parity_int(expr: str, int_vars: Set[str]) -> bool:
    if re.search(r"inline_route\s*->\s*parity_rank\b", expr):
        return True
    for v in int_vars:
        if re.fullmatch(rf"\s*{re.escape(v)}\s*", expr):
            return True
    return False


def audit_r2_inline_top8_parity(hpp_text: str, hip_text: str, seams_text: str) -> List[str]:
    errs: List[str] = []

    exp_hpp: Dict[str, str] = {}
    exp_u4: Dict[str, str] = {}
    exp_seams: Dict[str, str] = {}
    for mode, macros in MODES.items():
        for tag, txt, store in (
            ("imma_u4_experts.hpp", hpp_text, exp_hpp),
            ("imma_u4_experts.hip", hip_text, exp_u4),
            ("seams.cpp", seams_text, exp_seams),
        ):
            out, pe = preprocess_branches(txt, macros)
            store[mode] = strip_comments_preserve_lines(out)
            if pe:
                errs.append(f"R2_PP_IMBALANCE[{tag}:{mode}]: {pe}")

    # 1. ImmaU4InlineRoute trailing member contract
    for mode in ("HIP_CXX_HOST", "MUSA_DEVICE"):
        st = extract_struct_def(exp_hpp[mode], "ImmaU4InlineRoute")
        if not st:
            errs.append(f"R2_HDR_STRUCT_MISSING[{mode}]: ImmaU4InlineRoute missing")
        else:
            inner = st[st.find("{") + 1 : st.rfind("}")]
            fields = [f.strip() for f in inner.split(";") if f.strip()]
            if not fields or not re.fullmatch(r"int\s+parity_rank\s*=\s*-1", fields[-1]):
                errs.append(
                    f"R2_HDR_PARITY_RANK_CONTRACT[{mode}]: trailing field must be "
                    f"`int parity_rank = -1;` (got {fields[-1] if fields else '<empty>'!r})"
                )

    # 2. imma_u4_moe_decode_gu_sk2_256_kernel (HIP_DEVICE + MUSA_DEVICE)
    for mode in ("HIP_DEVICE", "MUSA_DEVICE"):
        fn_gu = extract_function_def(exp_u4[mode], "imma_u4_moe_decode_gu_sk2_256_kernel")
        if not fn_gu:
            errs.append(f"R2_GU_KERNEL_MISSING[{mode}]: imma_u4_moe_decode_gu_sk2_256_kernel missing")
            continue
        sig = fn_gu.split("{", 1)[0]
        if not re.search(r"int\s+parity_rank\s*=\s*-1", sig):
            errs.append(f"R2_GU_KERNEL_NO_PARITY_PARAM[{mode}]: kernel must accept `int parity_rank = -1`")

        ib = extract_if_constexpr_block(fn_gu, "INLINE_TOP8")
        if ib is None:
            errs.append(f"R2_GU_INLINE_TOP8_MISSING[{mode}]: INLINE_TOP8 block missing")
            continue

        pos_denom = ib.find("6.103515625e-5f")
        pos_parity = ib.find("parity_rank")
        if pos_denom < 0:
            errs.append(f"R2_GU_MISSING_DENOM_FLOOR[{mode}]: missing 6.103515625e-5f softmax floor")
        if pos_parity < 0:
            errs.append(f"R2_GU_UNUSED_PARITY[{mode}]: parity_rank never applied inside INLINE_TOP8")
        elif pos_denom >= 0 and pos_parity < pos_denom:
            errs.append(
                f"R2_GU_PARITY_BEFORE_SOFTMAX[{mode}]: parity_rank applied BEFORE global softmax denom "
                "(corrupts global normalization denominator!)"
            )

        after_denom = ib[max(0, pos_denom) :] if pos_denom >= 0 else ib
        if not re.search(r"&\s*1\s*\)\s*!=\s*parity_rank", after_denom):
            errs.append(f"R2_GU_PARITY_EXPR_MISSING[{mode}]: missing `((... & 1) != parity_rank)` check after denom")
        if "-1" not in after_denom or "0.0f" not in after_denom:
            errs.append(f"R2_GU_PARITY_NO_SENTINEL_WRITE[{mode}]: non-local d_ids/d_wts must write -1 and 0.0f")

        # Anti-shortcut: d_ids/d_wts write MUST NOT be gated behind an early `if (s_eid < 0) return;`
        # inside INLINE_TOP8 (if slot 0 is non-local, CTA (0,0) must still write all 8 d_ids/d_wts!).
        m_early_in_ib = re.search(r"if\s*\(\s*s_eid\s*<\s*0\s*\)\s*return\s*;", ib)
        pos_dids_in_ib = ib.find("d_ids[")
        if m_early_in_ib and (pos_dids_in_ib < 0 or m_early_in_ib.start() < pos_dids_in_ib):
            errs.append(
                f"R2_GU_EARLY_RETURN_BEFORE_DIDS_WRITE[{mode}]: early `if (s_eid < 0) return;` occurs "
                "BEFORE d_ids/d_wts write (when slot 0 is non-local, all 8 routing slots stay stale!)"
            )

        # Anti-shortcut: s_eid MUST be parity-filtered to -1 for non-local experts (inline ternary OR filtered var)
        m_seid = re.search(r"\bs_eid\s*=\s*([^;]+);", after_denom)
        if not m_seid:
            errs.append(f"R2_GU_SEID_MISSING[{mode}]: s_eid assignment missing inside INLINE_TOP8")
        else:
            rhs = m_seid.group(1).strip()
            seid_pos = m_seid.start()
            prior = after_denom[:seid_pos]
            inline_filtered = ("parity_rank" in rhs and "-1" in rhs and re.search(r"&\s*1", rhs) is not None)
            var_filtered = False
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", rhs):
                # Inspect every balanced `if (...)` block prior to s_eid assignment for `parity_rank` + `& 1` -> `rhs = -1`
                for m_if in re.finditer(r"\bif\s*\(", prior):
                    cond_p = extract_balanced(prior, m_if.end() - 1, "(", ")")
                    if not cond_p:
                        continue
                    if "parity_rank" not in cond_p or not re.search(r"&\s*1", cond_p):
                        continue
                    j = m_if.end() - 1 + len(cond_p)
                    while j < len(prior) and prior[j] in " \t\r\n":
                        j += 1
                    if j < len(prior) and prior[j] == "{":
                        stmt = extract_balanced(prior, j, "{", "}") or ""
                    else:
                        semi = prior.find(";", j)
                        stmt = prior[j : semi + 1] if semi >= 0 else prior[j:]
                    if re.search(rf"\b{re.escape(rhs)}\s*=\s*-1\b", stmt):
                        var_filtered = True
                        break
            if not (inline_filtered or var_filtered):
                errs.append(
                    f"R2_GU_SEID_NOT_PARITY_FILTERED[{mode}]: s_eid assigned `{rhs}` without verified "
                    "parity_rank -> -1 masking (non-local expert would still execute!)"
                )

        # Verify early-exit `if (s_eid < 0) return;` exists AFTER INLINE_TOP8
        ib_start = fn_gu.find("if constexpr (INLINE_TOP8)")
        ib_end = ib_start + len("if constexpr (INLINE_TOP8)") + len(ib) if ib_start >= 0 else 0
        if not re.search(r"if\s*\(\s*s_eid\s*<\s*0\s*\)\s*return\s*;", fn_gu[ib_end:]):
            errs.append(f"R2_GU_NO_SEID_EARLY_EXIT[{mode}]: missing post-INLINE_TOP8 `if (s_eid < 0) return;` guard")

    # 3. imma_u4_moe_decode Poka-Yoke & kernel launch argument forwarding (HIP_CXX_HOST + MUSA_DEVICE)
    for mode in ("HIP_CXX_HOST", "MUSA_DEVICE"):
        fn_dec = extract_function_def(exp_u4[mode], "imma_u4_moe_decode")
        if not fn_dec:
            errs.append(f"R2_DECODE_MISSING[{mode}]: imma_u4_moe_decode missing")
            continue

        bool_vars, int_vars = _collect_parity_aliases(fn_dec)

        if not re.search(r"inline_route\s*->\s*parity_rank\s*>=\s*0", fn_dec):
            errs.append(
                f"R2_DECODE_NO_PARITY_POKA_YOKE[{mode}]: imma_u4_moe_decode never checks `inline_route->parity_rank >= 0`"
            )
        else:
            pos_u3 = fn_dec.find("if (info.is_u3)")
            pos_mm = fn_dec.find("if (micro_mega_on")
            pos_zb = fn_dec.find("if (zero_bar_fused_on")
            pos_dd = fn_dec.find("if (use_dedup)")
            pre_u3 = fn_dec[:pos_u3] if pos_u3 >= 0 else fn_dec

            # Check early fail-closed guard on (n != 1 || info.is_u3) using balanced if(...) extraction
            parity_tokens = ["parity_rank"] + sorted(bool_vars)
            early_guard_ok = False
            for m_if in re.finditer(r"\bif\s*\(", pre_u3):
                cond_p = extract_balanced(pre_u3, m_if.end() - 1, "(", ")")
                if not cond_p:
                    continue
                if not any(re.search(rf"\b{re.escape(tok)}\b", cond_p) for tok in parity_tokens):
                    continue
                if not (re.search(r"\bn\s*!=\s*1\b", cond_p) and re.search(r"\binfo\.is_u3\b", cond_p)):
                    continue
                j = m_if.end() - 1 + len(cond_p)
                while j < len(pre_u3) and pre_u3[j] in " \t\r\n":
                    j += 1
                if j < len(pre_u3) and pre_u3[j] == "{":
                    stmt = extract_balanced(pre_u3, j, "{", "}") or ""
                else:
                    semi = pre_u3.find(";", j)
                    stmt = pre_u3[j : semi + 1] if semi >= 0 else pre_u3[j:]
                if re.search(r"\breturn\s+false\s*;", stmt):
                    early_guard_ok = True
                    break
            if not early_guard_ok:
                errs.append(
                    f"R2_DECODE_PARITY_LEAKS_TO_U3_OR_DEDUP[{mode}]: imma_u4_moe_decode must fail-closed "
                    "(return false before info.is_u3) when inline_route->parity_rank >= 0 with n != 1 or info.is_u3"
                )

            if pos_mm >= 0:
                mm_hdr = fn_dec[pos_mm : fn_dec.find("{", pos_mm)]
                if not _expr_references_negated_parity(mm_hdr, bool_vars):
                    errs.append(
                        f"R2_DECODE_PARITY_LEAKS_TO_MICRO_MEGA[{mode}]: micro_mega_on branch (n==1) does not "
                        f"exclude inline_route->parity_rank >= 0 (aliases={sorted(bool_vars)})"
                    )

            if pos_zb >= 0 and not early_guard_ok:
                zb_hdr = fn_dec[pos_zb : fn_dec.find("{", pos_zb)]
                if not _expr_references_negated_parity(zb_hdr, bool_vars):
                    errs.append(f"R2_DECODE_PARITY_LEAKS_TO_ZERO_BAR[{mode}]: zero_bar_fused_on leaks parity inline")

            if pos_dd >= 0 and not early_guard_ok:
                dd_hdr = fn_dec[pos_dd : fn_dec.find("{", pos_dd)]
                if not _expr_references_negated_parity(dd_hdr, bool_vars):
                    errs.append(f"R2_DECODE_PARITY_LEAKS_TO_DEDUP[{mode}]: use_dedup leaks parity inline")

        # Verify !use_sk2_gu fallback guard for do_inline_route
        if not re.search(r"if\s*\(\s*do_inline_route\s*&&\s*!\s*use_sk2_gu\s*\)\s*return\s+false\s*;", fn_dec):
            errs.append(f"R2_DECODE_NO_SK2_GUARD[{mode}]: missing `if (do_inline_route && !use_sk2_gu) return false;`")

        # Verify BOTH gu_sk2_256<true, true> and <false, true> launches pass parity_rank as trailing argument
        for tmpl in ("<true, true>", "<false, true>"):
            m_hdr = re.search(
                rf"imma_u4_moe_decode_gu_sk2_256_kernel\s*{re.escape(tmpl)}\s*<<<[^>]+>>>\s*\(",
                fn_dec,
            )
            if not m_hdr:
                errs.append(f"R2_DECODE_GU_LAUNCH_MISSING[{mode}:{tmpl}]: launch missing")
                continue
            arg_paren = extract_balanced(fn_dec, m_hdr.end() - 1, "(", ")")
            if arg_paren is None:
                errs.append(f"R2_DECODE_GU_LAUNCH_MALFORMED[{mode}:{tmpl}]: unbalanced call args")
                continue
            args = split_top_level_args(arg_paren[1:-1])
            parity_arg = args[-1] if args else ""
            if len(args) >= 2 and re.fullmatch(r"(?:sh_n_ff|sh_ff|512|256)", args[-1].strip()):
                parity_arg = args[-2]
            if not args or not _expr_references_parity_int(parity_arg, int_vars):
                errs.append(
                    f"R2_DECODE_GU_LAUNCH_NO_PARITY[{mode}:{tmpl}]: parity launch arg "
                    f"`{parity_arg or '<none>'}` is not inline_route->parity_rank or bound alias {sorted(int_vars)}"
                )

    # 4. seams.cpp moe_card contract (HIP_CXX_HOST)
    fn_mc = extract_function_def(exp_seams["HIP_CXX_HOST"], "moe_card")
    if not fn_mc:
        errs.append("R2_SEAMS_MOE_CARD_MISSING: moe_card not found in seams.cpp under HIP_CXX_HOST")
    else:
        # Collect local rank alias (e.g. `const int parity_rank_mc = tp2_eng_mc ? tp2_eng_mc->rank : -1;`)
        mc_rank_vars: Set[str] = set()
        for m in re.finditer(r"\b(?:const\s+)?int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=([^;]+);", fn_mc):
            if "tp2_eng_mc" in m.group(2) and "rank" in m.group(2) and "-1" in m.group(2):
                mc_rank_vars.add(m.group(1))

        def is_mc_rank_expr(expr: str) -> bool:
            e = expr.strip()
            if e in mc_rank_vars:
                return True
            m_tp3 = re.fullmatch(r"tp3_eng_mc\s*\?\s*-1\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", e)
            if m_tp3 and m_tp3.group(1) in mc_rank_vars:
                return True
            return ("tp2_eng_mc" in e and "rank" in e and "-1" in e)

        m_can = re.search(r"const\s+bool\s+can_inline_route\s*=([^;]+);", fn_mc, re.DOTALL)
        if not m_can:
            errs.append("R2_SEAMS_NO_CAN_INLINE_ROUTE: can_inline_route missing in moe_card")
        else:
            cexpr = m_can.group(1)
            if "split_parity_active" not in cexpr:
                errs.append(
                    "R2_SEAMS_UNBOUNDED_INLINE_ROUTE: can_inline_route dropped split_parity_active guard "
                    "(would enable inline route for rows > 1 or U3 under Sym-TP2!)"
                )
            elif not (re.search(r"rows\s*==\s*1", cexpr) and re.search(r"!\s*u4e\s*->\s*is_u3", cexpr)):
                errs.append(
                    "R2_SEAMS_BAD_PARITY_INLINE_GATE: can_inline_route under split_parity_active must require "
                    "`rows == 1` AND `!u4e->is_u3`"
                )

        # Sym-TP2 must never enter single-card down_combine
        m_cdc = re.search(r"const\s+bool\s+can_down_combine\s*=([^;]+);", fn_mc, re.DOTALL)
        if m_cdc and not re.search(r"!\s*split_parity_active\b", m_cdc.group(1)):
            errs.append(
                "R2_SEAMS_DOWN_COMBINE_PARITY_UNSAFE: can_down_combine dropped `!split_parity_active` "
                "(would double-add residual/shared expert and skip Sym-TP2 AllReduce!)"
            )

        m_inl = re.search(r"ImmaU4InlineRoute\s+inl_rt\s*\{([^}]+)\}", fn_mc, re.DOTALL)
        if not m_inl:
            errs.append("R2_SEAMS_NO_INL_RT: ImmaU4InlineRoute inl_rt missing in moe_card")
        else:
            iargs = split_top_level_args(m_inl.group(1))
            if len(iargs) < 5 or not is_mc_rank_expr(iargs[4]):
                errs.append(
                    f"R2_SEAMS_INL_RT_NO_RANK: ImmaU4InlineRoute inl_rt 5th arg must pass rank (-1 single-card), got {iargs!r}"
                )

        m_fb = re.search(r"if\s*\(\s*!ok\s*&&\s*layer_slots\s*&&\s*can_inline_route\s*\)\s*\{", fn_mc)
        if not m_fb:
            errs.append("R2_SEAMS_NO_INLINE_FALLBACK: missing `!ok && layer_slots && can_inline_route` fallback block")
        else:
            fb_blk = extract_balanced(fn_mc, m_fb.end() - 1, "{", "}") or ""
            m_rt = re.search(r"gm::musa_route_top8\s*\(", fb_blk)
            rt_paren = extract_balanced(fb_blk, m_rt.end() - 1, "(", ")") if m_rt else None
            rt_args = split_top_level_args(rt_paren[1:-1]) if rt_paren else []
            if len(rt_args) < 7 or not is_mc_rank_expr(rt_args[6]):
                errs.append(
                    f"R2_SEAMS_FALLBACK_ROUTE_NO_PARITY: fallback gm::musa_route_top8 must pass 7th arg parity rank, got {rt_args!r}"
                )
            if "sym_tp2_filter_parity_ids" not in fb_blk:
                errs.append(
                    "R2_SEAMS_FALLBACK_CARD_NO_PARITY: fallback e->route_card branch must retain sym_tp2_filter_parity_ids"
                )

    return errs


def audit_r3_repack_unroll(repack_text: str) -> List[str]:
    errs: List[str] = []
    exp: Dict[str, str] = {}
    for mode, macros in MODES.items():
        out, pe = preprocess_branches(repack_text, macros)
        exp[mode] = strip_comments_preserve_lines(out)
        if pe:
            errs.append(f"R3_REPACK_PP_IMBALANCE[{mode}]: {pe}")

    for mode in ("HIP_DEVICE", "MUSA_DEVICE"):
        fn = extract_function_def(exp[mode], "exec_c64_fw256_tile_2048")
        if not fn:
            errs.append(f"R3_REPACK_FN_MISSING[{mode}]: exec_c64_fw256_tile_2048 missing")
            continue
        if mode == "HIP_DEVICE" and re.search(r"#\s*pragma\s+unroll\s+1\b", fn):
            errs.append(
                "R3_REPACK_STILL_UNROLL1: exec_c64_fw256_tile_2048 under HIP_DEVICE still forces `#pragma unroll 1` "
                "(proven negative ROI on gfx1030 by rocprofv3!)"
            )
        if "for (int kt = 0; kt < k128; ++kt)" not in fn or "for (int kt = 0; kt < k64; ++kt)" not in fn:
            errs.append(f"R3_REPACK_LOOPS_BROKEN[{mode}]: k128 or k64 main loop damaged")

    return errs


# ---------------------------------------------------------------------------
# IEEE-754 Hardware-Level Oracle for INLINE_TOP8 + parity_rank & Poka-Yoke Model
# ---------------------------------------------------------------------------

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _sortable_u32(v: float) -> int:
    u = _f32_bits(v)
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def simulate_inline_top8_gu_sk2(
    logits: Sequence[float], n_expert: int, parity_rank: int
) -> Tuple[List[int], List[float], List[int]]:
    """Exact Wave32 simulator of gu_sk2_256 INLINE_TOP8 (1->2->4 softmax + post-softmax parity + s_eid)."""
    lane_k = [[0] * 8 for _ in range(32)]
    lane_v = [[_f32(-3.4e38)] * 8 for _ in range(32)]
    for tid in range(32):
        for s in range(8):
            eid = tid + s * 32
            if eid < n_expert:
                v = _f32(logits[eid])
                lane_v[tid][s] = v
                lane_k[tid][s] = (_sortable_u32(v) << 32) | (255 - eid)

    my_id = [0] * 32
    my_v = [_f32(-3.4e38)] * 32
    top0_v = _f32(-3.4e38)
    for j in range(8):
        bk = [0] * 32
        bv = [_f32(-3.4e38)] * 32
        for tid in range(32):
            best_k, best_v = lane_k[tid][0], lane_v[tid][0]
            for s in range(1, 8):
                if lane_k[tid][s] > best_k:
                    best_k, best_v = lane_k[tid][s], lane_v[tid][s]
            bk[tid], bv[tid] = best_k, best_v
        for off in (16, 8, 4, 2, 1):
            nk, nv = list(bk), list(bv)
            for tid in range(32):
                p = tid ^ off
                if bk[p] > bk[tid]:
                    nk[tid], nv[tid] = bk[p], bv[p]
            bk, bv = nk, nv
        win_id = 255 - (bk[0] & 0xFF)
        win_v = bv[0]
        if j == 0:
            top0_v = win_v
        my_id[j] = win_id
        my_v[j] = win_v
        lane_k[win_id & 31][win_id >> 5] = 0

    ev = [_f32(math.exp(_f32(my_v[tid] - top0_v))) if tid < 8 else 0.0 for tid in range(32)]
    acc = list(ev)
    for off in (1, 2, 4):
        nacc = list(acc)
        for tid in range(32):
            nacc[tid] = _f32(acc[tid] + acc[tid ^ off])
        acc = nacc
    denom = max(acc[0], _f32(6.103515625e-5))

    d_ids: List[int] = []
    d_wts: List[float] = []
    s_eids: List[int] = []
    for slot in range(8):
        oid = my_id[slot]
        ow = _f32(ev[slot] / denom)
        if parity_rank >= 0 and ((oid & 1) != parity_rank):
            oid = -1
            ow = 0.0
        d_ids.append(oid)
        d_wts.append(ow)
        s_eids.append(oid)
    return d_ids, d_wts, s_eids


def eval_poka_yoke_route_contract(
    split_parity: bool,
    rows: int,
    is_u3: bool,
    micro_mega_on: bool,
    zero_bar_on: bool,
    dedup_on: bool,
    use_sk2_gu: bool,
) -> Tuple[bool, str]:
    """Contract reference model for moe_card can_inline_route + imma_u4_moe_decode dispatch."""
    can_inline = (not split_parity) or (rows == 1 and not is_u3)
    if not can_inline:
        return False, "STANDALONE_ROUTE"
    parity_inline = split_parity
    if parity_inline and (rows != 1 or is_u3):
        return False, "REJECT_P0_FAIL_CLOSED"
    if is_u3:
        return True, "U3_INLINE"
    if micro_mega_on and not parity_inline and rows == 1:
        return True, "MICRO_MEGA_INLINE"
    if zero_bar_on and not parity_inline and 2 <= rows <= 4:
        return True, "ZERO_BAR_INLINE"
    if not use_sk2_gu:
        return False, "REJECT_NON_SK2"
    if dedup_on and 2 <= rows <= 8:
        return True, "DEDUP_INLINE"
    return True, "SK2_INLINE_PARITY" if parity_inline else "SK2_INLINE_SINGLE"


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (for R4: 0 FP + 20-mutant kill matrix)
# ---------------------------------------------------------------------------

GOLDEN_GDN_HPP = """\
#pragma once
namespace herd::leapquant {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept;
void leap_q4_gdn_raw_fp16_state_only_rN(int rows);
void leap_q4_gdn_raw_fp16_state_only_r1(int rows);
void leap_q4_gdn_raw_fp16_state_only_seqs4(int rows);
#endif
#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(int rows);
void leap_q4_ple_conv_res_seqs4_dparity(int rows);
void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(int rows);
void leap_gdn_raw_fp16_prewarm_barrier();
#endif
}
"""

GOLDEN_GDN_HIP = """\
namespace herd::leapquant {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct SeqBatch4 { int n = 0; };
inline SeqBatch4 pack_seq_batch4(int s) noexcept { return SeqBatch4{s}; }
template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>
__global__ void leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int rows) { (void)rows; }
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false>
__global__ void leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(SeqBatch4 s) { (void)s; }
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept {
#if defined(__MUSA_BUILD__)
    return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;
#else
    return true;
#endif
}
void leap_q4_gdn_raw_fp16_state_only_rN(int rows) { (void)rows; }
void leap_q4_gdn_raw_fp16_state_only_r1(int rows) { leap_q4_gdn_raw_fp16_state_only_rN(rows); }
void leap_q4_gdn_raw_fp16_state_only_seqs4(int rows) { (void)pack_seq_batch4(rows); }
#endif
#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(int rows) { (void)rows; }
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(int rows) { (void)rows; }
#endif
}
"""

GOLDEN_GDN_SEAMS = """\
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#include <dlfcn.h>
extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r1(int) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r2(int) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_rN(int) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_seqs4(int) noexcept;
#endif
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(int) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(int) noexcept;
bool musa_gdn_vsplit_wo_mode() noexcept { return false; }
bool musa_wo_perhead128_enabled() noexcept { return false; }
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
bool musa_gdn_skip_wo_q8(const void* e, const void* b, int n) noexcept { (void)e; (void)b; (void)n; return herd_imma_has_u4_dense != nullptr; }
bool musa_gdn_fuse_conv_epilogue_enabled() noexcept { return true; }
#endif
void gdn(int n, bool raw_fp16) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (raw_fp16 && musa_gdn_fuse_conv_epilogue_enabled() && leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
        (void)herd_imma_gdn_mixed2_conv_gates_r1;
        (void)herd_imma_gdn_mixed2_conv_gates_r2;
        (void)herd_imma_gdn_mixed2_conv_gates_rN;
        void* raw_wo_q8 = musa_gdn_skip_wo_q8(nullptr, nullptr, n) ? nullptr : nullptr;
#if defined(__MUSA_BUILD__)
        if (musa_gdn_vsplit_wo_mode()) { leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(n); return; }
        bool use_ph128 = musa_wo_perhead128_enabled(); (void)use_ph128;
#else
        const bool use_ph128 = false; (void)use_ph128;
#endif
        if (n == 1) leap_q4_gdn_raw_fp16_state_only_r1(1);
        else leap_q4_gdn_raw_fp16_state_only_rN(n);
        (void)raw_wo_q8;
    }
#endif
    { void* raw_wo_q8 = musa_gdn_skip_wo_q8(nullptr, nullptr, n) ? nullptr : nullptr; (void)raw_wo_q8; }
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (raw_fp16 && musa_gdn_fuse_conv_epilogue_enabled()) {
        (void)herd_imma_gdn_mixed2_conv_gates_seqs4;
        void* raw_wo_q8 = musa_gdn_skip_wo_q8(nullptr, nullptr, n) ? nullptr : nullptr; (void)raw_wo_q8;
#if defined(__MUSA_BUILD__)
        leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(n);
#else
        const bool use_ph128 = false; (void)use_ph128;
#endif
        leap_q4_gdn_raw_fp16_state_only_seqs4(n);
    }
#endif
    { void* raw_wo_q8 = musa_gdn_skip_wo_q8(nullptr, nullptr, n) ? nullptr : nullptr; (void)raw_wo_q8; }
    { void* raw_wo_q8 = musa_gdn_skip_wo_q8(nullptr, nullptr, n) ? nullptr : nullptr; (void)raw_wo_q8; }
}
"""

GOLDEN_U4_HPP = """\
#pragma once
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct ImmaU4InlineRoute {
    const float* rl = nullptr;
    int n_expert = 0;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    int parity_rank = -1;
};
#endif
}
"""

GOLDEN_U4_HIP = """\
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void imma_u4_moe_decode_gu_sk2_256_kernel(
    const void* const* d_slots_layer, const float* rl, int n_expert,
    int32_t* d_ids, float* d_wts, int parity_rank = -1) {
    __shared__ int32_t s_eid;
    if constexpr (INLINE_TOP8) {
#if defined(__HIP_DEVICE_COMPILE__)
        if (tid < 32) {
            const float denom = fmaxf(sum, 6.103515625e-5f);
            int32_t out_id = my_id;
            float out_w = ev / denom;
            if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            if (b32 == 0 && slot == 0 && tid < 8) {
                d_ids[tid] = out_id;
                d_wts[tid] = out_w;
            }
            if (tid == slot) s_eid = out_id;
        }
        __syncthreads();
#else
        if (tid < 8) {
            const float denom = fmaxf(sum, 6.103515625e-5f);
            int32_t out_id = sm.top8.s_ti[tid];
            float out_w = sm.top8.s_e[tid] / denom;
            if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            d_ids[tid] = out_id;
            d_wts[tid] = out_w;
        }
        if (tid == 0) {
            int32_t eid = sm.top8.s_ti[slot];
            if (parity_rank >= 0 && ((eid & 1) != parity_rank)) eid = -1;
            s_eid = eid;
        }
        __syncthreads();
#endif
    }
    if (s_eid < 0) return;
}

bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info, int n, const ImmaU4InlineRoute* inline_route) {
    const bool do_inline_route = (inline_route != nullptr);
    const bool inline_has_parity = do_inline_route && (inline_route->parity_rank >= 0);
    if (inline_has_parity && (n != 1 || info.is_u3)) return false;
    if (info.is_u3) { return true; }
    if (micro_mega_on && !inline_has_parity && n == 1) { return true; }
    if (zero_bar_fused_on && !inline_has_parity && n >= 2) { return true; }
    if (do_inline_route && !use_sk2_gu) return false;
    if (use_dedup) { return true; }
    const int inl_parity = do_inline_route ? inline_route->parity_rank : -1;
    if (run_sh_gu) {
        if (do_inline_route) {
            imma_u4_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts, inl_parity);
        }
    } else {
        if (do_inline_route) {
            imma_u4_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts, inl_parity);
        }
    }
    return true;
}
#endif
"""

GOLDEN_GM_SEAMS = """\
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#endif
#if defined(HERD_IMMA_REPACK_ENGINE)
bool moe_card(Engine* e, int index, int rows) {
    const auto* tp2_eng_mc = gm::sym_tp2_lookup_engine(e);
    const bool split_parity_active = (tp2_eng_mc != nullptr);
    const int parity_rank_mc = tp2_eng_mc ? tp2_eng_mc->rank : -1;
    const bool can_inline_route =
        (!split_parity_active || (rows == 1 && !u4e->is_u3)) && ds && is_qwen4;
    const gm::ImmaU4InlineRoute inl_rt{
        e->rl_, e->n_expert_, e->d_ids_, e->d_wts_, parity_rank_mc};
    const bool can_down_combine = !split_parity_active && q4_dc;
    bool ok = gm::imma_u4_moe_decode(can_inline_route ? &inl_rt : nullptr);
    if (!ok && layer_slots && can_inline_route) {
        bool rt_fb = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_, parity_rank_mc);
        if (!rt_fb) {
            rt_fb = e->route_card(index, rows, e->d_ids_, e->d_wts_);
            if (rt_fb && tp2_eng_mc) {
                (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_, tp2_eng_mc->rank, e->st_);
            }
        }
    }
    return ok;
}
extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept { return ptr != nullptr; }
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(int) noexcept { return true; }
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r2(int) noexcept { return true; }
extern "C" bool herd_imma_gdn_mixed2_conv_gates_rN(int) noexcept { return true; }
extern "C" bool herd_imma_gdn_mixed2_conv_gates_seqs4(int) noexcept { return true; }
#endif
"""

GOLDEN_REPACK = """\
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void
exec_c64_fw256_tile_2048(bool is_u4) {
    if (is_u4) {
        constexpr int k128 = 16;
        for (int kt = 0; kt < k128; ++kt) { acc += kt; }
    } else {
        constexpr int k64 = 32;
        for (int kt = 0; kt < k64; ++kt) { acc += kt; }
    }
}
#endif
"""


# ---------------------------------------------------------------------------
# Test Suite (Constrained Combinatorial Testing + Table-Driven Witnesses)
# ---------------------------------------------------------------------------

class WaveR4GdnO07AndInlineParityTest(unittest.TestCase):
    def test_subset_r1_gdn_o07_full_stack_and_e2e_weak_exports(self) -> None:
        """Subset {R1} + {R1, R2} cross-module closure: leapquant-v3 O-07 unlock <-> grouped-moe HIP exports."""
        errs = audit_r1_gdn_o07(
            HDR_GDN_GPU.read_text(encoding="utf-8"),
            SRC_GDN_HIP.read_text(encoding="utf-8"),
            SRC_GDN_SEAMS.read_text(encoding="utf-8"),
            SRC_GM_SEAMS.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R1 GDN O-07 audit failed:\n  - " + "\n  - ".join(errs))

    def test_subset_r2_inline_top8_parity_and_poka_yoke_static(self) -> None:
        """Subset {R2}: static contract across imma_u4_experts.{hpp,hip} and seams.cpp."""
        errs = audit_r2_inline_top8_parity(
            HDR_U4_EXP.read_text(encoding="utf-8"),
            SRC_U4_EXP.read_text(encoding="utf-8"),
            SRC_GM_SEAMS.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R2 INLINE_TOP8 parity audit failed:\n  - " + "\n  - ".join(errs))

    def test_subset_r2_algorithm_g_oracle_and_poka_yoke_tables(self) -> None:
        """Subset {R2} CCT: 168-coordinate IEEE-754 hardware oracle + 16-row Poka-Yoke decision table."""
        def make_dist(kind: str, n: int) -> List[float]:
            if kind == "normal_spread":
                return [math.sin(i * 1.37 + 0.2) * 5.0 - 0.01 * (i % 7) for i in range(n)]
            if kind == "all_ties_zero":
                return [0.0] * n
            if kind == "neg_zero_vs_pos_zero":
                return [-0.0 if (i % 2 == 0) else 0.0 for i in range(n)]
            if kind == "all_even_huge":
                return [12.0 - 0.02 * i if (i % 2 == 0) else -15.0 + 0.001 * i for i in range(n)]
            if kind == "all_odd_huge":
                return [12.0 - 0.02 * i if (i % 2 == 1) else -15.0 + 0.001 * i for i in range(n)]
            if kind == "extreme_neg_1e30":
                return [-1e30] * n
            if kind == "slot0_nonlocal_witness":
                # Guarantee top-0 is odd (id=1), slots 1..7 are mixed even/odd so rank=0 has slot0=-1
                # while still owning even slots 1,3,5,7 (exposing early-return-before-d_ids-write bugs!)
                arr = [-20.0 - 0.01 * i for i in range(n)]
                arr[1] = 10.0
                for k in range(1, 8):
                    arr[k + 1 if k + 1 < n else 0] = 9.0 - 0.5 * k
                return arr
            if kind == "denorm_underflow_floor":
                # Very sharp gap: top-0=0.0, others=-100.0 -> exp(0)=1.0, others=0.0; verifies
                # post-softmax parity preserves exact 0-ULP weight on winner and 0.0 on other rank.
                arr = [-100.0] * n
                arr[min(3, n - 1)] = 0.0
                return arr
            raise ValueError(kind)

        dists = (
            "normal_spread",
            "all_ties_zero",
            "neg_zero_vs_pos_zero",
            "all_even_huge",
            "all_odd_huge",
            "extreme_neg_1e30",
            "slot0_nonlocal_witness",
            "denorm_underflow_floor",
        )
        for n_expert in (8, 9, 32, 33, 128, 255, 256):
            for kind in dists:
                logits = make_dist(kind, n_expert)
                g_ids, g_w, g_seid = simulate_inline_top8_gu_sk2(logits, n_expert, -1)
                self.assertEqual(g_seid, g_ids)
                self.assertEqual(len(set(g_ids)), 8)
                self.assertTrue(all(0 <= eid < n_expert for eid in g_ids))

                i0, w0, s0 = simulate_inline_top8_gu_sk2(logits, n_expert, 0)
                i1, w1, s1 = simulate_inline_top8_gu_sk2(logits, n_expert, 1)
                self.assertEqual(s0, i0, f"rank=0 s_eid != d_ids on ({n_expert},{kind})")
                self.assertEqual(s1, i1, f"rank=1 s_eid != d_ids on ({n_expert},{kind})")

                for slot in range(8):
                    if (g_ids[slot] & 1) == 0:
                        self.assertEqual(i0[slot], g_ids[slot])
                        self.assertEqual(_f32_bits(w0[slot]), _f32_bits(g_w[slot]))
                        self.assertEqual((i1[slot], w1[slot], s1[slot]), (-1, 0.0, -1))
                    else:
                        self.assertEqual(i1[slot], g_ids[slot])
                        self.assertEqual(_f32_bits(w1[slot]), _f32_bits(g_w[slot]))
                        self.assertEqual((i0[slot], w0[slot], s0[slot]), (-1, 0.0, -1))
                self.assertAlmostEqual(sum(w0) + sum(w1), sum(g_w), places=6)

                # Distinct witness: slot0_nonlocal_witness forces slot 0 to be odd -> rank 0 has s0[0]==-1
                # yet MUST still publish non-empty local even slots in i0[1..7]!
                if kind == "slot0_nonlocal_witness":
                    self.assertEqual(s0[0], -1)
                    self.assertTrue(any(x >= 0 for x in i0[1:]))
                    self.assertLess(sum(w0), 0.9999)
                    self.assertLess(sum(w1), 0.9999)

        # Compact table-driven Poka-Yoke decision coordinates:
        # (split_parity, rows, is_u3, micro_mega, zero_bar, dedup, sk2) -> (allowed_inline, target_path)
        poka_yoke_table: Sequence[Tuple[Tuple[bool, int, bool, bool, bool, bool, bool], Tuple[bool, str]]] = (
            # Sym-TP2 legal single-token U4 SK2 (overrides micro_mega_on!)
            ((True, 1, False, False, False, False, True), (True, "SK2_INLINE_PARITY")),
            ((True, 1, False, True,  False, False, True), (True, "SK2_INLINE_PARITY")),
            ((True, 1, False, True,  True,  True,  True), (True, "SK2_INLINE_PARITY")),
            # Sym-TP2 fail-closed: non-SK2 geometry
            ((True, 1, False, False, False, False, False), (False, "REJECT_NON_SK2")),
            # Sym-TP2 fail-closed: U3 or rows > 1 MUST stay on standalone route
            ((True, 1, True,  False, False, False, True), (False, "STANDALONE_ROUTE")),
            ((True, 2, False, False, False, True,  True), (False, "STANDALONE_ROUTE")),
            ((True, 2, False, False, True,  True,  True), (False, "STANDALONE_ROUTE")),
            ((True, 4, False, False, False, True,  True), (False, "STANDALONE_ROUTE")),
            ((True, 8, False, False, False, True,  True), (False, "STANDALONE_ROUTE")),
            ((True, 2, True,  False, False, True,  True), (False, "STANDALONE_ROUTE")),
            # Single-card 0-regression (split_parity=False preserves all fast paths)
            ((False, 1, False, False, False, False, True), (True, "SK2_INLINE_SINGLE")),
            ((False, 1, False, True,  False, False, True), (True, "MICRO_MEGA_INLINE")),
            ((False, 1, True,  False, False, False, True), (True, "U3_INLINE")),
            ((False, 2, False, False, True,  True,  True), (True, "ZERO_BAR_INLINE")),
            ((False, 4, False, False, False, True,  True), (True, "DEDUP_INLINE")),
            ((False, 1, False, False, False, False, False), (False, "REJECT_NON_SK2")),
        )
        for coord, expected in poka_yoke_table:
            with self.subTest(poka_yoke_coord=coord):
                self.assertEqual(eval_poka_yoke_route_contract(*coord), expected)

    def test_subset_r3_repack_unroll1_reverted_for_rdna2(self) -> None:
        """Subset {R3} + {R2, R3}: imma_repack.hip removes negative-ROI #pragma unroll 1 under HIP_DEVICE."""
        errs = audit_r3_repack_unroll(SRC_REPACK.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "R3 imma_repack unroll audit failed:\n  - " + "\n  - ".join(errs))

    def test_subset_r4_adversarial_20_mutant_kill_matrix(self) -> None:
        """Subset {R4}: 0 FP on canonical golden + 20/20 single-fault mutants killed by exact rule ID."""
        # 0 FP check across all 3 auditors (including cross-module gm_seams_text)
        self.assertEqual(audit_r1_gdn_o07(GOLDEN_GDN_HPP, GOLDEN_GDN_HIP, GOLDEN_GDN_SEAMS, GOLDEN_GM_SEAMS), [])
        self.assertEqual(audit_r2_inline_top8_parity(GOLDEN_U4_HPP, GOLDEN_U4_HIP, GOLDEN_GM_SEAMS), [])
        self.assertEqual(audit_r3_repack_unroll(GOLDEN_REPACK), [])

        # Also verify inline-ternary style s_eid + direct inline_route->parity_rank style achieves 0 FP
        alt_u4_hip = (
            GOLDEN_U4_HIP
            .replace("if (tid == slot) s_eid = out_id;",
                     "if (tid == slot) s_eid = (parity_rank >= 0 && ((my_id & 1) != parity_rank)) ? -1 : my_id;")
            .replace("inl_parity);", "inline_route->parity_rank);")
        )
        self.assertEqual(audit_r2_inline_top8_parity(GOLDEN_U4_HPP, alt_u4_hip, GOLDEN_GM_SEAMS), [])

        mutants: List[Tuple[str, Callable[[], List[str]], str]] = [
            (
                "M01_HPP_DROP_SEQS4_HIP",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP.replace(
                        "void leap_q4_gdn_raw_fp16_state_only_seqs4(int rows);\n#endif\n#if defined(__MUSA_BUILD__)",
                        "#endif\n#if defined(__MUSA_BUILD__)\nvoid leap_q4_gdn_raw_fp16_state_only_seqs4(int rows);",
                    ),
                    GOLDEN_GDN_HIP, GOLDEN_GDN_SEAMS, GOLDEN_GM_SEAMS,
                ),
                "R1_HPP_MISSING_HIP_DECL",
            ),
            (
                "M02_HPP_LEAK_SPLITV_HIP",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP.replace(
                        "#endif\n#if defined(__MUSA_BUILD__)\nvoid leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(int rows);\n"
                        "void leap_q4_ple_conv_res_seqs4_dparity(int rows);\n"
                        "void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(int rows);",
                        "void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(int rows);\n#endif\n#if defined(__MUSA_BUILD__)\n"
                        "void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(int rows);\n"
                        "void leap_q4_ple_conv_res_seqs4_dparity(int rows);",
                    ),
                    GOLDEN_GDN_HIP, GOLDEN_GDN_SEAMS, GOLDEN_GM_SEAMS,
                ),
                "R1_HPP_MUSA_LEAK",
            ),
            (
                "M03_HIP_ALLOW_CALLS_MEGA",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP,
                    GOLDEN_GDN_HIP.replace("    return true;", "    return !musa_gdn_mega_fused_enabled();"),
                    GOLDEN_GDN_SEAMS, GOLDEN_GM_SEAMS,
                ),
                "R1_HIP_ALLOW_MUSA_LEAK",
            ),
            (
                "M04_SEAMS_Q4_LEAK_PERHEAD128",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP, GOLDEN_GDN_HIP,
                    GOLDEN_GDN_SEAMS.replace(
                        "        if (n == 1) leap_q4_gdn_raw_fp16_state_only_r1(1);",
                        "        (void)musa_wo_perhead128_enabled();\n        if (n == 1) leap_q4_gdn_raw_fp16_state_only_r1(1);",
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R1_SEAMS_Q4_MUSA_LEAK",
            ),
            (
                "M05_SEAMS_Q4_LEAK_DPARITY",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP, GOLDEN_GDN_HIP,
                    GOLDEN_GDN_SEAMS.replace(
                        "        leap_q4_gdn_raw_fp16_state_only_seqs4(n);",
                        "        leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(n);\n        leap_q4_gdn_raw_fp16_state_only_seqs4(n);",
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R1_SEAMS_Q4_MUSA_LEAK",
            ),
            (
                "M06_SEAMS_Q4_DROP_SEQS4_CALL",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP, GOLDEN_GDN_HIP,
                    GOLDEN_GDN_SEAMS.replace("        leap_q4_gdn_raw_fp16_state_only_seqs4(n);", "        // dropped"),
                    GOLDEN_GM_SEAMS,
                ),
                "R1_SEAMS_Q4_NO_STATE_SEQS4",
            ),
            (
                "M07_SEAMS_Q4_INCOMPLETE_SKIP_WO_Q8",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP, GOLDEN_GDN_HIP,
                    GOLDEN_GDN_SEAMS.replace("musa_gdn_skip_wo_q8(nullptr, nullptr, n)", "false", 3),
                    GOLDEN_GM_SEAMS,
                ),
                "R1_SEAMS_Q4_SKIP_WO_Q8_INCOMPLETE",
            ),
            (
                "M08_HDR_PARITY_RANK_NO_DEFAULT",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP.replace("int parity_rank = -1;", "int parity_rank;"),
                    GOLDEN_U4_HIP, GOLDEN_GM_SEAMS,
                ),
                "R2_HDR_PARITY_RANK_CONTRACT",
            ),
            (
                "M09_GU_PARITY_BEFORE_SOFTMAX",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace(
                        "            const float denom = fmaxf(sum, 6.103515625e-5f);",
                        "            if (parity_rank >= 0) my_id = -1;\n            const float denom = fmaxf(sum, 6.103515625e-5f);",
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_GU_PARITY_BEFORE_SOFTMAX",
            ),
            (
                "M10_GU_SEID_UNFILTERED",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace("if (tid == slot) s_eid = out_id;", "if (tid == slot) s_eid = my_id;"),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_GU_SEID_NOT_PARITY_FILTERED",
            ),
            (
                "M11_DECODE_NO_N1_U3_POKA_YOKE",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace("    if (inline_has_parity && (n != 1 || info.is_u3)) return false;\n", ""),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_DECODE_PARITY_LEAKS_TO_U3_OR_DEDUP",
            ),
            (
                "M12_DECODE_LEAKS_TO_MICRO_MEGA",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace(
                        "if (micro_mega_on && !inline_has_parity && n == 1)",
                        "if (micro_mega_on && n == 1)",
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_DECODE_PARITY_LEAKS_TO_MICRO_MEGA",
            ),
            (
                "M13_DECODE_LAUNCH_OMITS_PARITY",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace(
                        "inline_route->d_ids, inline_route->d_wts, inl_parity);",
                        "inline_route->d_ids, inline_route->d_wts);",
                        1,
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_DECODE_GU_LAUNCH_NO_PARITY",
            ),
            (
                "M14_SEAMS_UNBOUNDED_INLINE_ROWS",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP, GOLDEN_U4_HIP,
                    GOLDEN_GM_SEAMS.replace(
                        "(!split_parity_active || (rows == 1 && !u4e->is_u3)) && ds && is_qwen4;",
                        "ds && is_qwen4;",
                    ),
                ),
                "R2_SEAMS_UNBOUNDED_INLINE_ROUTE",
            ),
            (
                "M15_SEAMS_FALLBACK_DROPS_PARITY",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP, GOLDEN_U4_HIP,
                    GOLDEN_GM_SEAMS.replace(
                        "gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_, parity_rank_mc);",
                        "gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_);",
                    ),
                ),
                "R2_SEAMS_FALLBACK_ROUTE_NO_PARITY",
            ),
            (
                "M16_REPACK_REINTRODUCE_UNROLL1",
                lambda: audit_r3_repack_unroll(
                    GOLDEN_REPACK.replace(
                        "        for (int kt = 0; kt < k128; ++kt)",
                        "#if defined(__HIP_DEVICE_COMPILE__)\n#pragma unroll 1\n#endif\n        for (int kt = 0; kt < k128; ++kt)",
                    )
                ),
                "R3_REPACK_STILL_UNROLL1",
            ),
            (
                "M17_GU_EARLY_RETURN_BEFORE_DIDS_WRITE",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP,
                    GOLDEN_U4_HIP.replace(
                        "            if (b32 == 0 && slot == 0 && tid < 8) {",
                        "            if (s_eid < 0) return;\n            if (b32 == 0 && slot == 0 && tid < 8) {",
                    ),
                    GOLDEN_GM_SEAMS,
                ),
                "R2_GU_EARLY_RETURN_BEFORE_DIDS_WRITE",
            ),
            (
                "M18_SEAMS_DROP_DOWN_COMBINE_PARITY_GUARD",
                lambda: audit_r2_inline_top8_parity(
                    GOLDEN_U4_HPP, GOLDEN_U4_HIP,
                    GOLDEN_GM_SEAMS.replace(
                        "const bool can_down_combine = !split_parity_active && q4_dc;",
                        "const bool can_down_combine = q4_dc;",
                    ),
                ),
                "R2_SEAMS_DOWN_COMBINE_PARITY_UNSAFE",
            ),
            (
                "M19_GM_SEAMS_HIDE_O07_EXPORT_FROM_HIP",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP, GOLDEN_GDN_HIP, GOLDEN_GDN_SEAMS,
                    GOLDEN_GM_SEAMS.replace(
                        'extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(int) noexcept { return true; }',
                        '#if defined(__MUSA_BUILD__)\nextern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(int) noexcept { return true; }\n#endif',
                    ),
                ),
                "R1_GM_SEAMS_MISSING_HIP_EXPORT",
            ),
            (
                "M20_GDN_HIP_HIDE_SEQS4_KERNEL_FROM_HIP",
                lambda: audit_r1_gdn_o07(
                    GOLDEN_GDN_HPP,
                    GOLDEN_GDN_HIP.replace(
                        "template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false>\n"
                        "__global__ void leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(SeqBatch4 s) { (void)s; }",
                        "#if defined(__MUSA_BUILD__)\n"
                        "template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false>\n"
                        "__global__ void leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(SeqBatch4 s) { (void)s; }\n"
                        "#endif",
                    ),
                    GOLDEN_GDN_SEAMS, GOLDEN_GM_SEAMS,
                ),
                "R1_HIP_MISSING_CALLEE",
            ),
        ]

        self.assertEqual(len(mutants), 20)
        for mid, fn, expected_rule in mutants:
            with self.subTest(mutant=mid):
                res = fn()
                self.assertTrue(
                    any(e.startswith(expected_rule) for e in res),
                    f"Mutant {mid} ESCAPED! expected prefix {expected_rule!r}, got {res!r}",
                )


if __name__ == "__main__":
    unittest.main()
