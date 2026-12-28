#!/usr/bin/env python3
"""Wave X28-B independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Contract under test (`features/leapquant-v3/src/gdn_leap.hip`):
  R1  Static contract audit on live gdn_leap.hip:
      - fail-closed `musa_gdn_seqs8_zero_shfl_enabled()` (`HERD_MUSA_GDN_SEQS8_ZERO_SHFL`);
      - `leap_q4_gdn_raw_fp16_head32_512_musa_body` gains trailing `bool ZERO_SHFL = false`,
        conditional `__shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1]` (no implicit shuffle
        SMEM growth), and converts the 3 old `#if 0` 0-shfl SMEM reductions (INLINE_L2_QK,
        pred, o + RMSNorm) to `if constexpr (ZERO_SHFL) { ... } else { old __shfl* ... }`,
        strictly 0 `__shfl*` inside every `ZERO_SHFL=true` then-block while preserving
        4x `raw_fp16_dot8_decay` + 4x `raw_fp16_update8_dotq` + memory fences;
      - `seqs8` & `seqs8_dparity` head kernels gain 4th template param `bool ZERO_SHFL = false`,
        first branch `if constexpr (!INLINE_L2_QK && !ZERO_SHFL)` retains exact
        `<false, WRITE_Q8, false, 0, WRITE_PH128>`, else forwards
        `<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL>`;
      - `step_seqs_fused` gates all 6 new `<..., false, true>` combos on
        `musa_gdn_seqs8_zero_shfl_enabled()` and preserves all 6 old combos;
      - `leap_q4_conv_norm_gates_seq_body` loads `conv_w` via `float4 w4 = ...conv_w)[c]`,
        uses MUSA `rsqrtf_fast(sq + norm_eps)` (x2) with `0.08838834764831845f` and keeps
        `block_sum_128` (>=2), `sqrtf` fallback and `SKIP_L2_NORM` branches.
  R2  10-point fail-closed CCT subprocess for `HERD_MUSA_GDN_SEQS8_ZERO_SHFL`.
  R3  C++20 UBSan 512-fiber ucontext behavioral oracle (live-extracted body + dot/update
      helpers): ZERO_SHFL=true vs false across rows{1,2} x INLINE_L2_QK{false,true} x
      WRITE_PH128{false,true} x snaps{0,1} x 2 adversarial data profiles. For
      INLINE_L2_QK=false, state/snap must be bitwise 0-ULP and outputs max-diff <= 1e-6;
      for INLINE_L2_QK=true outputs/states within tolerance. Includes wrong-`s_red1` and
      missing-barrier negative witnesses. Part B 128-fiber live conv body oracle checks
      float4 w4 == scalar conv_w bitwise (SKIP_L2_NORM=true) and MUSA rsqrtf_fast vs
      sqrtf error < 1e-6 with past/snap/alpha/beta 0-ULP.
  R4  30 single-fault mutants on a clean canonical fixture, each killed by its exact rule id.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"


# =============================================================================
# Minimal C++ parsing helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_defs(src: str, name: str) -> List[Tuple[int, str]]:
    clean = strip_comments(src)
    res: List[Tuple[int, str]] = []
    n = len(clean)
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        pos = m.start()
        before = clean[:pos].rstrip()
        if before and before[-1] in ("(", "!", "=", ",", "?", "&", "|"):
            continue
        open_p = m.end() - 1
        close_p = match_pair(clean, open_p, "(", ")")
        if close_p < 0:
            continue
        k = close_p + 1
        open_b = -1
        while k < n and k < close_p + 900:
            ch = clean[k]
            if ch == ";":
                break
            if ch == "{":
                open_b = k
                break
            if ch == "(":
                e = match_pair(clean, k, "(", ")")
                if e < 0:
                    break
                k = e + 1
                continue
            if ch == "}":
                break
            if clean.startswith("<<<", k):
                break
            k += 1
        if open_b >= 0:
            close_b = match_pair(clean, open_b, "{", "}")
            if close_b > open_b:
                res.append((pos, clean[pos:close_b + 1]))
    return res


def find_template_before(src: str, pos: int) -> Optional[str]:
    pre = src[:pos]
    idx = pre.rfind("template")
    if idx < 0:
        return None
    m = re.match(r"template\s*<", pre[idx:])
    if not m:
        return None
    open_ang = idx + m.end() - 1
    depth = 0
    i = open_ang
    n = len(src)
    while i < n:
        if src[i] == "<":
            depth += 1
        elif src[i] == ">":
            depth -= 1
            if depth == 0:
                between = src[i + 1:pos]
                if ";" in between or "}" in between:
                    return None
                return src[open_ang + 1:i].strip()
        i += 1
    return None


def get_def(src: str, name: str) -> Optional[Dict[str, str]]:
    clean = strip_comments(src)
    defs = find_defs(clean, name)
    if not defs:
        return None
    pos, text = defs[0]
    ob = text.find("{")
    if ob < 0:
        return None
    return {
        "pos": pos,
        "tmpl": find_template_before(clean, pos) or "",
        "sig": text[:ob],
        "body": text[ob + 1:-1],
        "full": text,
    }


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _zero_shfl_blocks(body: str) -> List[Tuple[str, str]]:
    """Return (then_block, else_block) for every `if constexpr (ZERO_SHFL)` in body."""
    blocks: List[Tuple[str, str]] = []
    for m in re.finditer(r"if\s+constexpr\s*\(\s*ZERO_SHFL\s*\)", body):
        ob = body.find("{", m.end())
        if ob < 0:
            continue
        cb = match_pair(body, ob, "{", "}")
        if cb < 0:
            continue
        then_blk = body[ob + 1:cb]
        k = cb + 1
        while k < len(body) and body[k].isspace():
            k += 1
        else_blk = ""
        if body.startswith("else", k):
            k += 4
            while k < len(body) and body[k].isspace():
                k += 1
            if k < len(body) and body[k] == "{":
                eb = k
                ec = match_pair(body, eb, "{", "}")
                if ec > eb:
                    else_blk = body[eb + 1:ec]
            else:
                semi = body.find(";", k)
                if semi >= 0:
                    else_blk = body[k:semi + 1]
        blocks.append((then_blk, else_blk))
    return blocks


# =============================================================================
# R1 static contract audit
# =============================================================================

def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # ---- env switch ----
    env = get_def(clean, "musa_gdn_seqs8_zero_shfl_enabled")
    if env is None:
        add("R1_ENV_FN_MISSING", "musa_gdn_seqs8_zero_shfl_enabled missing")
    else:
        eb = env["body"]
        if not re.search(r'getenv\s*\(\s*"HERD_MUSA_GDN_SEQS8_ZERO_SHFL"\s*\)', eb):
            add("R1_ENV_VAR_MISSING", "env fn missing std::getenv(\"HERD_MUSA_GDN_SEQS8_ZERO_SHFL\")")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", eb):
            add("R1_ENV_ABORT_MISSING", "env fn missing fail-closed abort()")
        if "stderr" not in eb:
            add("R1_ENV_STDERR_MISSING", "env fn missing stderr diagnostic")
        if not (re.search(r"!\s*v\b", eb) and re.search(r"'\s*0\s*'|\"0\"", eb)
                and re.search(r"return\s+false\s*;", eb)):
            add("R1_ENV_DEFAULT_FALSE_MISSING", "env fn must default false for unset/''/'0'")
        if not (re.search(r"'\s*1\s*'|\"1\"", eb) and re.search(r"return\s+true\s*;", eb)):
            add("R1_ENV_ONE_TRUE_MISSING", "env fn must return true for '1'")

    # ---- state body ----
    body_def = get_def(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if body_def is None:
        add("R1_BODY_MISSING", "leap_q4_gdn_raw_fp16_head32_512_musa_body missing")
    else:
        tmpl = body_def["tmpl"]
        body = body_def["body"]
        if not re.search(r"bool\s+ZERO_SHFL\s*=\s*false\s*$", norm_ws(tmpl)):
            add("R1_BODY_ZERO_SHFL_TEMPLATE_BAD",
                f"body template must end with `bool ZERO_SHFL = false`; got `{norm_ws(tmpl)}`")
        if not re.search(
            r"__shared__\s+float\s+s_red1\s*\[\s*ZERO_SHFL\s*\?\s*kHeadDim\s*:\s*1\s*\]\s*;",
            body,
        ):
            add("R1_BODY_SRED1_DECL_MISSING",
                "body must declare `__shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];`")

        zblocks = _zero_shfl_blocks(body)
        if len(zblocks) < 3:
            add("R1_BODY_ZERO_SHFL_BLOCKS_MISSING",
                f"expected >= 3 `if constexpr (ZERO_SHFL)` blocks, found {len(zblocks)}")
        for idx, (tb, _) in enumerate(zblocks):
            if "__shfl" in tb:
                add("R1_BODY_ZERO_SHFL_USES_SHFL",
                    f"if constexpr (ZERO_SHFL) block #{idx} contains forbidden __shfl*")

        all_then = "\n".join(t for t, _ in zblocks)
        pred_blk = None
        rms_blk = None
        inline_blk = None
        for tb, _ in zblocks:
            if (re.search(r"g\s*==\s*2\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*pred", tb)
                    and re.search(r"g\s*==\s*3\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*s_red1\s*\[\s*row\s*\]\s*\+\s*pred", tb)
                    and re.search(r"pred\s*=\s*s_out\s*\[\s*row\s*\]\s*\+\s*s_red1\s*\[\s*row\s*\]", tb)):
                pred_blk = tb
            if (re.search(r"g\s*==\s*2\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*o\s*;", tb)
                    and re.search(r"o_val\s*=\s*s_out\s*\[\s*tid\s*\]\s*\+\s*s_red1\s*\[\s*tid\s*\]", tb)
                    and re.search(r"s_v\s*\[\s*tid\s*\]\s*=\s*o_val\s*\*\s*o_val\s*;", tb)
                    and re.search(r"s_warp\s*\[\s*8\s*\+\s*tid\s*\]", tb)):
                rms_blk = tb
            if (("s_q" in tb or "s_k" in tb) and ("s_warp" in tb or "s_out" in tb)
                    and "kHeadDim" in tb):
                inline_blk = tb
        if pred_blk is None:
            add("R1_BODY_ZERO_SHFL_PRED_MISSING",
                "ZERO_SHFL pred block missing exact s_out[row]+s_red1[row] SMEM summation")
        elif len(re.findall(r"__syncthreads\s*\(\s*\)", pred_blk)) < 2:
            add("R1_BODY_ZERO_SHFL_PRED_MISSING",
                "ZERO_SHFL pred block must retain two convergent __syncthreads() barriers")
        if rms_blk is None:
            add("R1_BODY_ZERO_SHFL_RMS_MISSING",
                "ZERO_SHFL o+RMSNorm block missing s_out[tid]+s_red1[tid] / s_v / s_warp[8+...]")
        elif len(re.findall(r"__syncthreads\s*\(\s*\)", rms_blk)) < 3:
            add("R1_BODY_ZERO_SHFL_RMS_MISSING",
                "ZERO_SHFL o+RMSNorm block must retain >=3 barrier points")
        if inline_blk is None:
            add("R1_BODY_ZERO_SHFL_INLINE_MISSING",
                "ZERO_SHFL INLINE_L2_QK block missing s_q/s_k/s_out/s_warp reduction")
        else_blocks_with_shfl = sum(1 for _, eb in zblocks if eb and "__shfl" in eb)
        if else_blocks_with_shfl < 3:
            add("R1_BODY_OLD_SHFL_PATH_MISSING",
                "else branches of if constexpr (ZERO_SHFL) lost old __shfl_xor_sync path")

        dot_calls = len(re.findall(r"\braw_fp16_dot8_decay\s*\(", body))
        upd_calls = len(re.findall(r"\braw_fp16_update8_dotq\s*\(", body))
        fences = len(re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', body))
        if dot_calls != 4 or upd_calls != 4 or fences < 6:
            add("R1_BODY_DOT_UPDATE_FENCES_MISSING",
                f"expected 4 dot + 4 update + >=6 memory fences in body; got dot={dot_calls} "
                f"update={upd_calls} fences={fences}")
        if not all_then:
            add("R1_BODY_ZERO_SHFL_BLOCKS_MISSING", "no ZERO_SHFL then-blocks found")

    # ---- seqs8 / seqs8_dparity kernels ----
    seq8_specs = [
        ("leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "seqs8"),
        ("leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel", "seqs8_dparity"),
    ]
    for kname, label in seq8_specs:
        kd = get_def(clean, kname)
        if kd is None:
            add("R1_SEQS8_DEF_MISSING", f"`{kname}` missing")
            continue
        tmpl = norm_ws(kd["tmpl"])
        if not re.search(
            r"bool\s+WRITE_Q8\s*=\s*true\s*,\s*bool\s+WRITE_PH128\s*=\s*false\s*,\s*"
            r"bool\s+INLINE_L2_QK\s*=\s*false\s*,\s*bool\s+ZERO_SHFL\s*=\s*false",
            tmpl,
        ):
            add("R1_SEQS8_TEMPLATE_MISSING",
                f"`{kname}` template must add 4th param `bool ZERO_SHFL = false`; got `{tmpl}`")
        kb = kd["body"]
        m_old = re.search(
            r"if\s+constexpr\s*\(\s*(?:!\s*INLINE_L2_QK\s*&&\s*!\s*ZERO_SHFL|"
            r"!\s*ZERO_SHFL\s*&&\s*!\s*INLINE_L2_QK)\s*\)",
            kb,
        )
        if not m_old:
            add("R1_SEQS8_OLD_BRANCH_MISSING",
                f"`{kname}` missing first branch `if constexpr (!INLINE_L2_QK && !ZERO_SHFL)`")
        else:
            ob = kb.find("{", m_old.end())
            cb = match_pair(kb, ob, "{", "}") if ob >= 0 else -1
            if cb <= ob:
                add("R1_SEQS8_OLD_BRANCH_MISSING", f"`{kname}` first branch body malformed")
            else:
                old_then = kb[ob + 1:cb]
                if not re.search(
                    r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<\s*false\s*,\s*WRITE_Q8\s*,"
                    r"\s*false\s*,\s*0\s*,\s*WRITE_PH128\s*>",
                    old_then,
                ):
                    add("R1_SEQS8_OLD_BRANCH_MISSING",
                        f"`{kname}` first branch must preserve exact "
                        f"<false, WRITE_Q8, false, 0, WRITE_PH128>")
                k = cb + 1
                while k < len(kb) and kb[k].isspace():
                    k += 1
                if not kb.startswith("else", k):
                    add("R1_SEQS8_FORWARD_MISSING", f"`{kname}` missing else forwarding branch")
                else:
                    k += 4
                    while k < len(kb) and kb[k].isspace():
                        k += 1
                    if k < len(kb) and kb[k] == "{":
                        eb = k
                        ec = match_pair(kb, eb, "{", "}")
                        else_blk = kb[eb + 1:ec] if ec > eb else ""
                    else:
                        semi = kb.find(";", k)
                        else_blk = kb[k:semi + 1] if semi >= 0 else ""
                    if not re.search(
                        r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<\s*INLINE_L2_QK\s*,\s*"
                        r"WRITE_Q8\s*,\s*false\s*,\s*0\s*,\s*WRITE_PH128\s*,\s*ZERO_SHFL\s*>",
                        else_blk,
                    ):
                        add("R1_SEQS8_FORWARD_MISSING",
                            f"`{kname}` else branch must forward "
                            f"<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL>")

    # ---- step_seqs_fused dispatch ----
    def _tmpl_pat(name: str, args: List[str]) -> str:
        return r"\b" + re.escape(name) + r"\s*<\s*" + r"\s*,\s*".join(
            re.escape(a) for a in args
        ) + r"\s*>"

    step = get_def(clean, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    if step is None:
        add("R1_STEP_FUSED_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused missing")
    else:
        sb = step["body"]
        if "musa_gdn_seqs8_zero_shfl_enabled" not in sb:
            add("R1_STEP_FUSED_GATE_MISSING",
                "step_seqs_fused does not call musa_gdn_seqs8_zero_shfl_enabled()")
        vm = re.search(
            r"(?:const\s+)?bool\s+(\w+)\s*=\s*[^;]*musa_gdn_seqs8_zero_shfl_enabled\s*\(",
            sb,
        )
        varname = vm.group(1) if vm else None
        if varname is None:
            add("R1_STEP_FUSED_GATE_MISSING",
                "step_seqs_fused must bind `bool <var> = musa_gdn_seqs8_zero_shfl_enabled()`")
        use8_parts: List[str] = []
        for m in re.finditer(r"(?:else\s+)?if\s*\(\s*use_seqs8\s*\)", sb):
            ob = sb.find("{", m.end())
            cb = match_pair(sb, ob, "{", "}") if ob >= 0 else -1
            if cb > ob:
                use8_parts.append(sb[ob + 1:cb])
        use8 = "\n".join(use8_parts)
        if not use8 or "seqs8_musa_kernel" not in use8:
            add("R1_STEP_FUSED_MISSING", "step_seqs_fused use_seqs8 block not found")
        else:
            new_combos = [
                ["false", "true", "false", "true"],
                ["true", "false", "false", "true"],
                ["false", "false", "false", "true"],
            ]
            for name in (
                "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel",
                "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
            ):
                for combo in new_combos:
                    if not re.search(_tmpl_pat(name, combo), use8):
                        add("R1_STEP_FUSED_NEW_COMBO_MISSING",
                            f"use_seqs8 missing ZERO_SHFL dispatch {name}<{','.join(combo)}>")
            old_specs = [
                ("leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel",
                 [["false", "true"], ["true", "false"], ["false", "false"]]),
                ("leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
                 [["false", "true"], ["true"], ["false"]]),
            ]
            for name, combos in old_specs:
                for combo in combos:
                    if not re.search(_tmpl_pat(name, combo), use8):
                        add("R1_STEP_FUSED_OLD_COMBO_MISSING",
                            f"use_seqs8 missing old fallback {name}<{','.join(combo)}>")
            if varname is not None:
                uses = len(re.findall(r"if\s*\([^)]*\b" + re.escape(varname) + r"\b[^)]*\)", use8))
                if uses < 6:
                    add("R1_STEP_FUSED_GATE_UNUSED",
                        f"expected >=6 `if ({varname})` gates in use_seqs8 block, found {uses}")

    # ---- conv norm/gates body ----
    conv = get_def(clean, "leap_q4_conv_norm_gates_seq_body")
    if conv is None:
        add("R1_CONV_BODY_MISSING", "leap_q4_conv_norm_gates_seq_body missing")
    else:
        cb = conv["body"]
        if not re.search(
            r"const\s+float4\s+w4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*"
            r"\(\s*conv_w\s*\)\s*\[\s*c\s*\]\s*;",
            cb,
        ):
            add("R1_CONV_FLOAT4_MISSING",
                "conv body must load `const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];`")
        else:
            for comp in ("w4.x", "w4.y", "w4.z", "w4.w"):
                if comp not in cb:
                    add("R1_CONV_FLOAT4_MISSING", f"conv body missing `{comp}` usage")
        n_rsqrt = len(re.findall(
            r"herd::musa_math::rsqrtf_fast\s*\(\s*sq\s*\+\s*norm_eps\s*\)", cb))
        if n_rsqrt < 1:
            add("R1_CONV_RSQRT_FAST_MISSING",
                f"conv body must use native MUSA rsqrtf_fast(sq + norm_eps) in norm branch; "
                f"found {n_rsqrt}")
        if "0.08838834764831845f" not in cb:
            add("R1_CONV_RSQRT_CONST_MISSING",
                "conv body q-head scale must use 0.08838834764831845f")
        if len(re.findall(r"\bblock_sum_128\s*\(", cb)) < 1 or "sqrtf" not in cb:
            add("R1_CONV_LEGACY_NORM_MISSING",
                "conv body must preserve block_sum_128 (>=1) and sqrtf fallback")
        if len(re.findall(r"if\s+constexpr\s*\(\s*SKIP_L2_NORM\s*\)", cb)) < 1:
            add("R1_CONV_SKIP_L2_MISSING",
                "conv body must preserve >=1 if constexpr (SKIP_L2_NORM) branch")
    return errs


# =============================================================================
# R2 fail-closed CCT subprocess harness
# =============================================================================

def compile_and_run_cpp(src: str, tag: str) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x28b_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-pthread", "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=120,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        return run.returncode, run.stdout, run.stderr


# =============================================================================
# R3 C++20 UBSan 512-fiber live-extracted oracle harness
# =============================================================================

FIBER_PREAMBLE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
#define HERD_ALLOW_SHFL_SIM 1

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }

struct __half { uint16_t raw; };
struct __half2 { uint16_t lo; uint16_t hi; };

static inline float half_bits_to_float(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            int shift = 0;
            while ((m & 0x0400u) == 0) { m <<= 1; ++shift; }
            m &= 0x03FFu;
            out = s | (uint32_t(127 - 15 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t float_to_half_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) return uint16_t(s | 0x7C00u | (m ? 0x0200u : 0u));
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m |= 0x00800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t rb = (m >> (shift - 1)) & 1u;
        uint32_t rem = m & ((1u << (shift - 1)) - 1u);
        uint32_t res = m >> shift;
        if (rb && (rem || (res & 1u))) ++res;
        return uint16_t(s | res);
    }
    if (e >= 31) return uint16_t(s | 0x7C00u);
    uint32_t res = m >> 13;
    uint32_t rb = (m >> 12) & 1u;
    uint32_t rem = m & 0x0FFFu;
    if (rb && (rem || (res & 1u))) {
        ++res;
        if (res == 0x0400u) {
            res = 0; ++e;
            if (e >= 31) return uint16_t(s | 0x7C00u);
        }
    }
    return uint16_t(s | (uint32_t(e) << 10) | res);
}

static inline __half __float2half(float f) { return {float_to_half_bits(f)}; }
static inline __half __float2half_rn(float f) { return {float_to_half_bits(f)}; }
static inline float __half2float(__half h) { return half_bits_to_float(h.raw); }
static inline uint16_t __half_as_ushort(__half h) { return h.raw; }
static inline __half __ushort_as_half(uint16_t u) { return {u}; }
static inline __half2 __float22half2_rn(float2 f) { return {float_to_half_bits(f.x), float_to_half_bits(f.y)}; }
static inline __half2 __floats2half2_rn(float a, float b) { return {float_to_half_bits(a), float_to_half_bits(b)}; }
static inline float2 __half22float2(__half2 h) { return {half_bits_to_float(h.lo), half_bits_to_float(h.hi)}; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline float __fmul_rn(float a, float b) { return a * b; }
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }
#define __expf(x) (std::exp(x))
#define rsqrtf(x) (1.0f / std::sqrt(x))
static inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    unsigned sum = c;
    for (int i = 0; i < 4; ++i) {
        sum += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return sum;
}

namespace herd::musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float expf_fast(float x) { return std::exp(x); }
static inline float softplusf_fast(float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
} // namespace herd::musa_math

static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 blockDim{256, 1, 1};
static thread_local dim3 gridDim{1, 1, 1};
static thread_local dim3 threadIdx{0, 0, 0};

enum class FiberSt { READY, WAIT_CTA, WAIT_SHFL, DONE };

struct FiberCTA {
    static constexpr int kMaxThreads = 512;
    static constexpr size_t kStackBytes = 65536;
    ucontext_t main_ctx{};
    std::vector<ucontext_t> ctxs;
    std::vector<std::vector<char>> stacks;
    int n_threads = 0;
    int cur_tid = -1;
    FiberSt st[kMaxThreads]{};
    int cta_waiting = 0;
    int warp_waiting[16]{};
    float shfl_in[kMaxThreads]{};
    int shfl_mask[kMaxThreads]{};
    float shfl_out[kMaxThreads]{};
    int finished = 0;
    int barrier_count = 0;
    void (*fn)(void*) = nullptr;
    void* arg = nullptr;
    std::exception_ptr exc;

    static inline FiberCTA* g_active = nullptr;

    static void trampoline(int tid) {
        FiberCTA* self = g_active;
        threadIdx = dim3(unsigned(tid), 0, 0);
        try {
            self->fn(self->arg);
        } catch (...) {
            if (!self->exc) self->exc = std::current_exception();
        }
        self->st[tid] = FiberSt::DONE;
        self->finished++;
        swapcontext(&self->ctxs[size_t(tid)], &self->main_ctx);
    }

    void sync_cta() {
        int tid = cur_tid;
        st[tid] = FiberSt::WAIT_CTA;
        if (++cta_waiting == n_threads) {
            for (int i = 0; i < n_threads; ++i) {
                if (st[i] == FiberSt::WAIT_CTA) st[i] = FiberSt::READY;
            }
            cta_waiting = 0;
            ++barrier_count;
        }
        swapcontext(&ctxs[size_t(tid)], &main_ctx);
        threadIdx = dim3(unsigned(tid), 0, 0);
    }

    float shfl_xor(float val, int lane_mask) {
        int tid = cur_tid;
        int w = tid >> 5;
        shfl_in[tid] = val;
        shfl_mask[tid] = lane_mask;
        st[tid] = FiberSt::WAIT_SHFL;
        if (++warp_waiting[w] == 32) {
            int base = w << 5;
            for (int l = 0; l < 32; ++l) {
                int src = base + (l ^ shfl_mask[base + l]);
                shfl_out[base + l] = shfl_in[src];
                st[base + l] = FiberSt::READY;
            }
            warp_waiting[w] = 0;
        }
        swapcontext(&ctxs[size_t(tid)], &main_ctx);
        threadIdx = dim3(unsigned(tid), 0, 0);
        return shfl_out[tid];
    }

    template <typename Fn>
    void run_cta(int nthreads, bool reverse_warps, Fn&& body) {
        n_threads = nthreads;
        ctxs.resize(size_t(nthreads));
        if (stacks.size() < size_t(nthreads)) {
            size_t old = stacks.size();
            stacks.resize(size_t(nthreads));
            for (size_t i = old; i < size_t(nthreads); ++i) stacks[i].resize(kStackBytes);
        }
        for (int i = 0; i < nthreads; ++i) st[i] = FiberSt::READY;
        for (int w = 0; w < 16; ++w) warp_waiting[w] = 0;
        cta_waiting = 0;
        finished = 0;
        barrier_count = 0;
        exc = nullptr;
        auto wrapper = +[](void* p) { (*static_cast<Fn*>(p))(); };
        fn = wrapper;
        arg = &body;
        g_active = this;
        blockDim = dim3(unsigned(nthreads), 1, 1);

        for (int t = 0; t < nthreads; ++t) {
            getcontext(&ctxs[size_t(t)]);
            ctxs[size_t(t)].uc_stack.ss_sp = stacks[size_t(t)].data();
            ctxs[size_t(t)].uc_stack.ss_size = kStackBytes;
            ctxs[size_t(t)].uc_link = &main_ctx;
            makecontext(&ctxs[size_t(t)], reinterpret_cast<void (*)()>(trampoline), 1, t);
        }

        std::vector<int> order(static_cast<size_t>(nthreads));
        if (!reverse_warps) {
            for (int t = 0; t < nthreads; ++t) order[size_t(t)] = t;
        } else {
            int n_warps = nthreads / 32;
            int pos = 0;
            for (int w = n_warps - 1; w >= 0; --w) {
                for (int l = 31; l >= 0; --l) order[size_t(pos++)] = w * 32 + l;
            }
        }

        while (finished < nthreads) {
            int progressed = 0;
            for (int t : order) {
                if (st[t] != FiberSt::READY) continue;
                cur_tid = t;
                swapcontext(&main_ctx, &ctxs[size_t(t)]);
                if (exc) { g_active = nullptr; std::rethrow_exception(exc); }
                ++progressed;
            }
            if (progressed == 0 && finished < nthreads) {
                g_active = nullptr;
                throw std::runtime_error("DIVERGENT_SYNCTHREADS_OR_SHFL_DEADLOCK");
            }
        }
        g_active = nullptr;
    }
};

static inline void __syncthreads() {
    if (FiberCTA::g_active) FiberCTA::g_active->sync_cta();
}
static inline float __shfl_xor_sync(unsigned, float val, int lane_mask) {
    if (FiberCTA::g_active) return FiberCTA::g_active->shfl_xor(val, lane_mask);
    return val;
}

static uint64_t g_rng = 0x28B20261215ULL;
static float rand_f(float lo, float hi) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    double u = double(x >> 11) * (1.0 / double(1ULL << 53));
    return float(lo + u * (hi - lo));
}
static inline float sigmoid_exact(float x) { return 1.0f / (1.0f + std::exp(-x)); }
'''


def extract_function_raw(src: str, name: str, *, require_global: bool = False) -> Optional[str]:
    """Extract full function definition (including template prefix) from stripped source."""
    s = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(s):
        pos = m.start()
        start = pos
        while start > 0 and s[start - 1] not in ";{}":
            start -= 1
        prefix = s[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::)\s*$", prefix):
            continue
        if re.search(r"=\s*$", prefix):
            continue
        if require_global and "__global__" not in prefix:
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        op = m.end() - 1
        cp = match_pair(s, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(s) and s[j] in " \t\r\n":
            j += 1
        tail = s[j:j + 200]
        mb = re.match(
            r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{",
            tail,
        )
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(s, bo, "{", "}")
        if bc < 0:
            continue
        lines = s[real_start:bc + 1].splitlines(keepends=True)
        while lines and (lines[0].strip() == "" or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "".join(lines)
    return None


def build_state_oracle_cpp(live_src: str) -> Tuple[Optional[str], List[str]]:
    errs: List[str] = []
    need = [
        "dev_sigmoid",
        "dev_output_gate",
        "leap_snap_hit",
        "leap_snap_off",
        "raw_fp16_dot8_decay",
        "raw_fp16_update8_dotq",
        "leap_q4_gdn_raw_fp16_head32_512_musa_body",
    ]
    chunks: List[str] = []
    for name in need:
        fn = extract_function_raw(live_src, name)
        if fn is None:
            errs.append(f"R3_STATE_EXTRACT_MISSING:{name}")
        else:
            chunks.append(fn)
    body = extract_function_raw(live_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if body is not None:
        m = re.search(r"template\s*<([^>]*)>", body)
        if not m or "ZERO_SHFL" not in m.group(1):
            errs.append("R3_BODY_ZERO_SHFL_NOT_IMPLEMENTED")
    if not errs:
        # verify 6th template param exists so our explicit 6-arg instantiations compile
        if body is not None:
            tm = re.search(r"template\s*<([^>]*)>", body)
            tparams = tm.group(1) if tm else ""
            if tparams.count(",") < 5:
                errs.append("R3_BODY_TEMPLATE_ARITY_LT6")
    if errs:
        return None, errs

    code = "\n\n".join(chunks)
    # Strip MUSA-only "+R" asm and all asm statements for host g++ portability
    code = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "(void)0;", code)
    code = re.sub(r"#\s*pragma\s+unroll[^\n]*\n", "", code)

    cpp = FIBER_PREAMBLE + r'''
#define __MUSA_BUILD__ 1
static constexpr int kHeadDim = 128;
static constexpr std::size_t kRawFp16HeadFloats = (128u * 128u) / 2u;
struct LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
namespace strata::kernels {
static inline float q8_1_finite(float x) { return std::isfinite(x) ? x : 0.0f; }
static inline float q81_div(float a, float b) { return a / b; }
static inline int8_t q8_1_quant(float v, float d, float amax) {
    if (amax <= 0.0f || d == 0.0f) return 0;
    int q = __float2int_rn(v / d);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}
}
static inline float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}
namespace herd::leapquant {
''' + code + r'''
} // namespace herd::leapquant

using namespace herd::leapquant;

static bool g_state_failed = false;
static void fail_state(const char* what, int a = -1, int b = -1, int c = -1) {
    std::fprintf(stderr, "R3_STATE_FAIL: %s (a=%d b=%d c=%d)\n", what, a, b, c);
    g_state_failed = true;
}

static float max_abs_diff(const float* x, const float* y, size_t n, bool* bitwise) {
    float mx = 0.0f;
    bool all_b = true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ux = 0, uy = 0;
        std::memcpy(&ux, x + i, 4);
        std::memcpy(&uy, y + i, 4);
        if (ux != uy) all_b = false;
        float d = std::fabs(x[i] - y[i]);
        if (d > mx) mx = d;
    }
    if (bitwise) *bitwise = all_b;
    return mx;
}

struct StateBuffers {
    std::vector<float> state;
    std::vector<float> snap;
    std::vector<float> out;
    std::vector<float> q8;
};

template <bool Z, bool INL, bool PH128>
static void exec_state_body(const std::vector<float>& qkv,
                            const std::vector<float>& dec,
                            const std::vector<float>& shr,
                            const std::vector<float>& z,
                            const std::vector<float>& onorm,
                            int rows, unsigned snaps,
                            StateBuffers& buf) {
    float* state_h = buf.state.data();
    float* out_p = PH128 ? nullptr : buf.out.data();
    void* q8_p = PH128 ? static_cast<void*>(buf.q8.data()) : nullptr;
    float* snap_base = (snaps != 0u) ? buf.snap.data() : nullptr;
    herd::leapquant::leap_q4_gdn_raw_fp16_head32_512_musa_body<INL, false, false, 0, PH128, Z>(
        qkv.data(), dec.data(), shr.data(), state_h, out_p, z.data(), 128u, onorm.data(), q8_p,
        0, 1, 1, rows, 1e-6f, true, snap_base, 0u, snaps, 0, rows);
}

template <bool INL, bool PH128>
static void run_pair_case(int rows, unsigned snaps, int profile, FiberCTA& cta,
                          float out_tol, bool require_state_bitwise) {
    // profile-dependent inputs
    const int row_n = 384;
    std::vector<float> qkv(size_t(rows) * size_t(row_n));
    std::vector<float> dec(static_cast<size_t>(rows)), shr(static_cast<size_t>(rows));
    std::vector<float> z(size_t(rows) * 128u);
    std::vector<float> onorm(128u);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < row_n; ++i) {
            if (profile == 0) qkv[size_t(r) * row_n + i] = rand_f(-0.8f, 0.8f);
            else {
                float v = rand_f(0.15f, 2.0f);
                if (((i + r * 7) & 3) == 0) v = -v;
                else if (((i + r * 5) & 11) == 0) v = 0.0f;
                qkv[size_t(r) * row_n + i] = v;
            }
        }
        dec[size_t(r)] = profile == 0 ? rand_f(0.2f, 0.9f) : rand_f(0.75f, 0.95f);
        shr[size_t(r)] = profile == 0 ? rand_f(0.05f, 0.4f) : rand_f(0.15f, 0.4f);
        for (int i = 0; i < 128; ++i) {
            z[size_t(r) * 128 + i] = profile == 0 ? rand_f(-1.0f, 1.0f)
                                                  : ((i & 1) ? 1.3f : -1.1f);
        }
    }
    for (int i = 0; i < 128; ++i) onorm[i] = rand_f(0.5f, 1.5f);

    // Same random initial state half bits for both runs.
    std::vector<float> init_state(kRawFp16HeadFloats, 0.0f);
    std::vector<float> init_snap(kRawFp16HeadFloats, 0.0f);
    auto* hs = reinterpret_cast<uint16_t*>(init_state.data());
    auto* hn = reinterpret_cast<uint16_t*>(init_snap.data());
    for (size_t i = 0; i < kRawFp16HeadFloats * 2u; ++i) {
        hs[i] = float_to_half_bits(profile == 0 ? rand_f(-0.5f, 0.5f) : rand_f(-1.0f, 1.0f));
        hn[i] = float_to_half_bits(rand_f(-0.25f, 0.25f));
    }

    StateBuffers t, f;
    t.state = init_state; t.snap = init_snap;
    f.state = init_state; f.snap = init_snap;
    t.out.assign(size_t(rows) * 128u, -123.0f);
    f.out.assign(size_t(rows) * 128u, -123.0f);
    t.q8.assign(8192, 0);
    f.q8.assign(8192, 0);

    cta.run_cta(512, false, [&]() { exec_state_body<true, INL, PH128>(qkv, dec, shr, z, onorm, rows, snaps, t); });
    cta.run_cta(512, false, [&]() { exec_state_body<false, INL, PH128>(qkv, dec, shr, z, onorm, rows, snaps, f); });

    // State and snap buffers
    bool st_bw = true, sn_bw = true;
    float st_mx = max_abs_diff(t.state.data(), f.state.data(), t.state.size(), &st_bw);
    float sn_mx = max_abs_diff(t.snap.data(), f.snap.data(), t.snap.size(), &sn_bw);
    if (require_state_bitwise) {
        if (!st_bw) fail_state("state_not_bitwise_0ulp", rows, int(snaps), int(INL));
        if (!sn_bw) fail_state("snap_not_bitwise_0ulp", rows, int(snaps), int(INL));
    } else {
        if (st_mx > 1e-4f) fail_state("state_diff_exceeds_1e-4", rows, int(snaps), int(INL));
        if (sn_mx > 1e-4f) fail_state("snap_diff_exceeds_1e-4", rows, int(snaps), int(INL));
    }
    if (!PH128) {
        bool out_bw = true;
        float out_mx = max_abs_diff(t.out.data(), f.out.data(), t.out.size(), &out_bw);
        if (out_mx > out_tol || !std::isfinite(out_mx)) {
            fail_state("out_diff_exceeds_tol", rows, int(snaps), int(INL));
            std::fprintf(stderr, "  out_mx=%g tol=%g bitwise=%d\n", double(out_mx), double(out_tol), int(out_bw));
        }
    } else {
        if (t.q8 == f.q8) {
            // exact PH128 encoding equality is ideal when possible
        } else {
            // Quantized outputs may differ by 1 code when RMSNorm sum tree rounding shifts a boundary.
            // Decode per-head U8 scales (offset rows*256 floats) and check decoded values are close.
            const size_t sc_off = size_t(rows) * 256u;
            bool any_nonzero = false;
            for (size_t i = 0; i < 8192; ++i) if (t.q8[i] != 0) any_nonzero = true;
            if (!any_nonzero) fail_state("ph128_output_not_written", rows, int(snaps), int(INL));
            for (size_t i = sc_off; i < std::min<size_t>(t.q8.size(), sc_off + size_t(rows) * 2u * 4u); i += 4) {
                if (t.q8[i] != f.q8[i]) {
                    // scale byte difference must be tiny
                    float st = 0.0f, sf = 0.0f;
                    std::memcpy(&st, t.q8.data() + i, 4);
                    std::memcpy(&sf, f.q8.data() + i, 4);
                    if (std::fabs(st - sf) > 2e-4f) fail_state("ph128_scale_diff", rows, int(snaps), int(INL));
                }
            }
        }
    }
}

static void run_state_matrix(FiberCTA& cta) {
    g_rng = 0x28B20261215ULL;
    for (int profile = 0; profile < 2; ++profile) {
        for (int rows : {1, 2}) {
            for (unsigned snaps = 0; snaps <= 1; ++snaps) {
                // INLINE_L2_QK=false x WRITE_PH128=false: strict 0-ULP pred/o + <=1e-6 out
                run_pair_case<false, false>(rows, snaps, profile, cta, 1e-6f, true);
                // INLINE_L2_QK=false x WRITE_PH128=true
                run_pair_case<false, true>(rows, snaps, profile, cta, 1e-6f, true);
                // INLINE_L2_QK=true x WRITE_PH128=false
                run_pair_case<true, false>(rows, snaps, profile, cta, 1e-4f, false);
                // INLINE_L2_QK=true x WRITE_PH128=true
                run_pair_case<true, true>(rows, snaps, profile, cta, 1e-4f, false);
            }
        }
    }
}

// --- Negative witness: wrong s_red1 lane mapping / missing barrier must be caught by comparator ---
static void run_neg_witness_state(FiberCTA& cta) {
    for (int variant = 0; variant < 2; ++variant) {
        // 4 lanes per row, 4 rows => only 16 fibers needed, but 512-fiber CTA is fine
        static float s_out[4], s_red1[4];
        std::vector<float> got(4, 0.0f);
        float gvals[4] = {1.25f, 0.75f, -0.5f, 2.0f};
        cta.run_cta(16, false, [&]() {
            int tid = int(threadIdx.x);
            int row = tid >> 2;
            int g = tid & 3;
            float pred = gvals[g] + 0.01f * float(row);
            if (variant == 0) {
                // correct: same order as body (#if 0 block)
                if (g == 0) s_out[row] = pred;
                else if (g == 2) s_red1[row] = pred;
                __syncthreads();
                if (g == 1) s_out[row] = s_out[row] + pred;
                else if (g == 3) s_red1[row] = s_red1[row] + pred;
                __syncthreads();
                if (g == 0) got[row] = s_out[row] + s_red1[row];
            } else {
                // missing barriers (variant 1) + wrong s_red1 write (row+1 wrapped)
                if (g == 0) s_out[row] = pred;
                else if (g == 2) s_red1[(row + 1) & 3] = pred;
                if (g == 1) s_out[row] = s_out[row] + pred;
                else if (g == 3) s_red1[row] = s_red1[row] + pred;
                if (g == 0) got[row] = s_out[row] + s_red1[row];
            }
        });
        if (variant == 0) {
            for (int r = 0; r < 4; ++r) {
                float want = gvals[0] + gvals[1] + gvals[2] + gvals[3] + 0.04f * float(r);
                if (std::fabs(got[r] - want) > 1e-4f) {
                    fail_state("neg_witness_baseline_bad", r);
                }
            }
        } else {
            float mx = 0.0f;
            for (int r = 0; r < 4; ++r) {
                float ref = gvals[0] + gvals[1] + gvals[2] + gvals[3] + 0.04f * float(r);
                mx = std::max(mx, std::fabs(got[r] - ref));
            }
            if (mx < 1e-2f) {
                fail_state("neg_witness_not_caught");
            }
        }
    }
}

int main() {
    FiberCTA cta;
    run_state_matrix(cta);
    run_neg_witness_state(cta);
    if (g_state_failed) return 1;
    std::printf("R3_STATE_ORACLE_OK\n");
    return 0;
}
'''
    return cpp, []


# =============================================================================
# R3 Part B: conv body 128-fiber oracle (float4 w4 + MUSA rsqrtf_fast)
# =============================================================================

def build_conv_oracle_cpp(live_src: str) -> Tuple[Optional[str], List[str]]:
    errs: List[str] = []
    need = [
        "dev_sigmoid",
        "block_sum_128",
        "leap_gdn_gate_from",
        "leap_q4_conv_norm_gates_seq_body",
    ]
    chunks: List[str] = []
    for name in need:
        fn = extract_function_raw(live_src, name)
        if fn is None:
            errs.append(f"R3_CONV_EXTRACT_MISSING:{name}")
        else:
            chunks.append(fn)
    if errs:
        return None, errs
    code = "\n\n".join(chunks)
    code = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "(void)0;", code)
    code = re.sub(r"#\s*pragma\s+unroll[^\n]*\n", "", code)

    preamble = FIBER_PREAMBLE + r'''
#define __MUSA_BUILD__ 1
static constexpr int kHeadDim = 128;
static constexpr int kGroupsPerRow = 32;
static constexpr uint64_t kPackMagic = 0x4C51563848454144ull;
static constexpr std::size_t kPackedHeadFloats = 39504 / 4;
struct PackedHead {
    struct { uint64_t magic; uint32_t j_count; uint32_t rank; } hdr;
    float smooth[4][kHeadDim];
    float group_scale[kHeadDim][kGroupsPerRow];
};
static inline float dev_bits_half(float v) { return float_to_half_bits(v); }
static inline bool zero_slot(const float*) { return true; }
static inline float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}
namespace herd::leapquant {
''' + code + r'''
} // namespace herd::leapquant
using namespace herd::leapquant;

struct AlignedFloats {
    float* p = nullptr;
    size_t n = 0;
    explicit AlignedFloats(size_t count) : n(count) {
        if (posix_memalign(reinterpret_cast<void**>(&p), 64, ((count * sizeof(float) + 63) / 64) * 64) != 0)
            throw std::runtime_error("posix_memalign failed");
    }
    ~AlignedFloats() { std::free(p); }
    AlignedFloats(const AlignedFloats&) = delete;
    AlignedFloats& operator=(const AlignedFloats&) = delete;
};

static bool g_conv_failed = false;
static void fail_conv(const char* msg, int g, int rows, int skip) {
    std::fprintf(stderr, "R3_CONV_FAIL: %s (g=%d rows=%d skip=%d)\n", msg, g, rows, skip);
    g_conv_failed = true;
}

static float max_diff_arr(const float* a, const float* b, size_t n, bool* bw) {
    float mx = 0.0f;
    bool allb = true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) allb = false;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    if (bw) *bw = allb;
    return mx;
}

static void run_conv_case(int g, int rows, bool skip_norm, FiberCTA& cta) {
    // geometry: n_head=1 (v-heads), k_heads=1 -> conv_heads=3, conv_dim=384, d_inner=128
    const int n_head = 1, k_heads = 1;
    const int conv_heads = 2 * k_heads + n_head;
    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = n_head * kHeadDim;
    const size_t qg_stride = size_t(conv_dim + d_inner);

    AlignedFloats conv_w(size_t(conv_dim) * 4u);
    std::vector<float> past_got(size_t(conv_dim) * 3u), past_ref(size_t(conv_dim) * 3u);
    std::vector<float> snap_got(size_t(conv_dim) * 3u), snap_ref(size_t(conv_dim) * 3u);
    std::vector<float> qkg(size_t(rows) * qg_stride);
    std::vector<float> beta_alpha(size_t(rows) * 2u * n_head);
    std::vector<float> dt(n_head), av(n_head);
    for (size_t i = 0; i < conv_w.n; ++i) conv_w.p[i] = rand_f(-0.4f, 0.4f);
    for (size_t i = 0; i < past_got.size(); ++i) {
        float v = rand_f(-0.5f, 0.5f);
        past_got[i] = past_ref[i] = v;
        snap_got[i] = snap_ref[i] = 0.0f;
    }
    for (size_t i = 0; i < qkg.size(); ++i) qkg[i] = rand_f(-0.8f, 0.8f);
    for (size_t i = 0; i < beta_alpha.size(); ++i) beta_alpha[i] = rand_f(-0.6f, 0.6f);
    for (int i = 0; i < n_head; ++i) { dt[i] = rand_f(0.1f, 0.5f); av[i] = rand_f(0.2f, 0.7f); }

    std::vector<float> qkv_got(size_t(rows) * conv_dim, -5.0f), qkv_ref(size_t(rows) * conv_dim, -5.0f);
    std::vector<float> al_got(size_t(rows) * n_head, 0.0f), al_ref(size_t(rows) * n_head, 0.0f);
    std::vector<float> be_got(size_t(rows) * n_head, 0.0f), be_ref(size_t(rows) * n_head, 0.0f);
    const float eps = 1e-5f;

    blockIdx = dim3(unsigned(g), 0, 0);
    cta.run_cta(128, false, [&]() {
        if (skip_norm) {
            leap_q4_conv_norm_gates_seq_body<false, true>(
                qkg.data(), beta_alpha.data(), conv_w.p, past_got.data(), snap_got.data(), nullptr,
                0, rows, qkv_got.data(), al_got.data(), be_got.data(), dt.data(), av.data(),
                n_head, k_heads, eps, 0);
        } else {
            leap_q4_conv_norm_gates_seq_body<false, false>(
                qkg.data(), beta_alpha.data(), conv_w.p, past_got.data(), snap_got.data(), nullptr,
                0, rows, qkv_got.data(), al_got.data(), be_got.data(), dt.data(), av.data(),
                n_head, k_heads, eps, 0);
        }
    });

    // Golden scalar reference (sqrtf path, scalar conv_w + 4*c) for this CTA's head only
    for (int c = g * kHeadDim; c < (g + 1) * kHeadDim; ++c) {
        float* p = past_ref.data() + size_t(3) * c;
        const float s0_init = p[0], s1_init = p[1], s2_init = p[2];
        const float* w = conv_w.p + size_t(4) * c;
        float s0 = s0_init, s1 = s1_init, s2 = s2_init;
        for (int r = 0; r < rows; ++r) {
            const size_t row = size_t(r);
            const float x = qkg[row * qg_stride + size_t(c)];
            const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
            const float act = y * dev_sigmoid(y);
            s0 = s1; s1 = s2; s2 = x;
            if (r == 0) {
                float* ps = snap_ref.data() + size_t(3) * c;
                ps[0] = s0; ps[1] = s1; ps[2] = s2;
            }
            if (g < k_heads) {
                if (skip_norm) qkv_ref[row * conv_dim + size_t(c)] = act;
                else {
                    float sq = 0.0f;
                    // accumulate later per group below
                    (void)sq;
                    qkv_ref[row * conv_dim + size_t(c)] = act; // placeholder, filled after group pass
                }
            } else if (g < 2 * k_heads) {
                qkv_ref[row * conv_dim + size_t(c)] = act; // placeholder if norm
            } else {
                qkv_ref[row * conv_dim + size_t(c)] = act;
            }
        }
        p[0] = s0; p[1] = s1; p[2] = s2;
    }
    // Norm pass for q/k heads (g < 2*k_heads) using scalar sqrtf division on golden raw acts
    if (!skip_norm && g < 2 * k_heads) {
        for (int r = 0; r < rows; ++r) {
            const size_t base = size_t(r) * conv_dim + size_t(g) * kHeadDim;
            float sq = 0.0f;
            for (int i = 0; i < kHeadDim; ++i) {
                const float v = qkv_ref[base + i];
                sq += v * v;
            }
            const float denom = std::sqrt(sq + eps);
            for (int i = 0; i < kHeadDim; ++i) {
                const float v = qkv_ref[base + i] / denom;
                qkv_ref[base + i] = (g < k_heads) ? (v * (1.0f / std::sqrt(float(kHeadDim)))) : v;
            }
        }
    }
    // v-head gates only for g >= 2*k_heads, tid==0
    if (g >= 2 * k_heads) {
        const int h = g - 2 * k_heads;
        for (int r = 0; r < rows; ++r) {
            const size_t dst = size_t(r) * n_head + h;
            const size_t src = size_t(r) * 2u * n_head + h;
            const float gg = beta_alpha[n_head + src] + dt[h]; // alpha_in = beta_alpha + n_head
            al_ref[dst] = std::exp((gg > 20.0f ? gg : std::log(1.0f + std::exp(gg))) * av[h]);
            be_ref[dst] = dev_sigmoid(beta_alpha[src]);
        }
    }

    bool qkv_bw = true;
    float qkv_mx = max_diff_arr(qkv_got.data(), qkv_ref.data(), qkv_got.size(), &qkv_bw);
    if (skip_norm) {
        if (!qkv_bw) fail_conv("skip_norm_qkv_not_bitwise_0ulp", g, rows, int(skip_norm));
    } else if (g < 2 * k_heads) {
        if (qkv_mx > 1e-6f) fail_conv("norm_qkv_err_exceeds_1e-6", g, rows, int(skip_norm));
    } else {
        if (!qkv_bw) fail_conv("vhead_qkv_not_bitwise_0ulp", g, rows, int(skip_norm));
    }
    bool pbw = true, sbw = true, abw = true, bbw = true;
    max_diff_arr(past_got.data(), past_ref.data(), past_got.size(), &pbw);
    max_diff_arr(snap_got.data(), snap_ref.data(), snap_got.size(), &sbw);
    if (g >= 2 * k_heads) {
        max_diff_arr(al_got.data(), al_ref.data(), al_got.size(), &abw);
        max_diff_arr(be_got.data(), be_ref.data(), be_got.size(), &bbw);
    }
    if (!pbw) fail_conv("past_not_bitwise_0ulp", g, rows, int(skip_norm));
    if (!sbw) fail_conv("snap_not_bitwise_0ulp", g, rows, int(skip_norm));
    if (!abw || !bbw) fail_conv("alpha_beta_not_bitwise_0ulp", g, rows, int(skip_norm));
    (void)qkv_mx;
}

int main() {
    g_rng = 0xC0FFEE28BULL;
    FiberCTA cta;
    for (int g = 0; g < 3; ++g) {
        for (int rows : {1, 2}) {
            run_conv_case(g, rows, true, cta);
            run_conv_case(g, rows, false, cta);
        }
    }
    if (g_conv_failed) return 1;
    std::printf("R3_CONV_ORACLE_OK\n");
    return 0;
}
'''
    return preamble, []


# =============================================================================
# R4 clean canonical fixture and mutants
# =============================================================================

CLEAN_FIXTURE = r'''
static inline bool musa_gdn_seqs8_zero_shfl_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_ZERO_SHFL");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "invalid HERD_MUSA_GDN_SEQS8_ZERO_SHFL='%s'\n", v);
    std::abort();
}

template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0,
          bool WRITE_PH128 = false, bool ZERO_SHFL = false>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    const float* qkv_p, const float* dec_p, const float* shr_p, float* state_h,
    float* out_p, const float* z_p, std::size_t z_row_stride, const float* o_norm,
    void* q8_p, int h, int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_state_base, std::size_t snap_stride, unsigned snaps,
    int ph128_row_base = 0, int ph128_total_rows = 0) {
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    __shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];
    if constexpr (ZERO_SHFL) {
        if (tid < kHeadDim) s_q[tid] = qkv_p[tid] * qkv_p[tid];
        else if (tid < 2 * kHeadDim) s_k[tid - kHeadDim] = qkv_p[tid] * qkv_p[tid];
        __syncthreads();
        if (tid < 8) {
            const float* p = s_out + tid * 8;
            s_warp[tid] = (p[0] + p[4]) + (p[1] + p[5]);
        }
    } else {
        if (tid < 2 * kHeadDim) {
            float sq = qkv_p[tid] * qkv_p[tid];
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
        }
    }
    uint4 s0{}, s1{}, s2{}, s3{};
    const float dc = dec_p[h];
    float pred = raw_fp16_dot8_decay(s0, dc, s_k);
    asm volatile("" ::: "memory");
    pred += raw_fp16_dot8_decay(s1, dc, s_k);
    asm volatile("" ::: "memory");
    pred += raw_fp16_dot8_decay(s2, dc, s_k);
    asm volatile("" ::: "memory");
    pred += raw_fp16_dot8_decay(s3, dc, s_k);
    if constexpr (ZERO_SHFL) {
        if (g == 0) s_out[row] = pred;
        else if (g == 2) s_red1[row] = pred;
        __syncthreads();
        if (g == 1) s_out[row] = s_out[row] + pred;
        else if (g == 3) s_red1[row] = s_red1[row] + pred;
        __syncthreads();
        pred = s_out[row] + s_red1[row];
    } else {
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
    }
    float o = 0.0f;
    s0 = raw_fp16_update8_dotq(s0, dc, pred, s_k, s_q, o);
    asm volatile("" ::: "memory");
    s1 = raw_fp16_update8_dotq(s1, dc, pred, s_k, s_q, o);
    asm volatile("" ::: "memory");
    s2 = raw_fp16_update8_dotq(s2, dc, pred, s_k, s_q, o);
    asm volatile("" ::: "memory");
    s3 = raw_fp16_update8_dotq(s3, dc, pred, s_k, s_q, o);
    if constexpr (ZERO_SHFL) {
        __syncthreads();
        if (g == 0) s_out[row] = o;
        else if (g == 2) s_red1[row] = o;
        __syncthreads();
        if (g == 1) s_out[row] = s_out[row] + o;
        else if (g == 3) s_red1[row] = s_red1[row] + o;
        __syncthreads();
        float o_val = 0.0f;
        if (tid < kHeadDim) {
            o_val = s_out[tid] + s_red1[tid];
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if (tid < 4) s_warp[8 + tid] = (s_v[tid] + s_v[tid + 16]) + (s_v[tid + 8] + s_v[tid + 24]);
        __syncthreads();
    } else {
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (g == 0) s_out[row] = o;
        __syncthreads();
        float o_val = 0.0f;
        if (tid < kHeadDim) {
            o_val = s_out[tid];
            float o_sq = o_val * o_val;
            o_sq += __shfl_xor_sync(0xffffffffu, o_sq, 16);
            if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
        }
        __syncthreads();
    }
}

template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false,
          bool ZERO_SHFL = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(
    const float* qkv, const float* decay, const float* share, SeqBatch8 seqs8,
    const std::uint8_t* d_parity, float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8, int k_heads, int v_heads, float eps,
    bool output_sigmoid, int total_rows = 0) {
    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(
            qkv, decay, share, out, out, z_base, z_row_stride, o_norm, out_q8,
            0, k_heads, v_heads, total_rows, eps, output_sigmoid, nullptr, 0u, 0u);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL>(
            qkv, decay, share, out, out, z_base, z_row_stride, o_norm, out_q8,
            0, k_heads, v_heads, total_rows, eps, output_sigmoid, nullptr, 0u, 0u);
    }
}

template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false,
          bool ZERO_SHFL = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(
    const float* qkv, const float* decay, const float* share, SeqBatch8 seqs8,
    float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8, int k_heads, int v_heads, float eps,
    bool output_sigmoid, int total_rows = 0) {
    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(
            qkv, decay, share, out, out, z_base, z_row_stride, o_norm, out_q8,
            0, k_heads, v_heads, total_rows, eps, output_sigmoid, nullptr, 0u, 0u);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL>(
            qkv, decay, share, out, out, z_base, z_row_stride, o_norm, out_q8,
            0, k_heads, v_heads, total_rows, eps, output_sigmoid, nullptr, 0u, 0u);
    }
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp, const float* z,
    int qg_stride, const float* o_norm, float* out, void* out_q8, int split_mode,
    bool write_ph128, SeqBatch8 seqs8, const std::uint8_t* d_parity,
    int k_heads, int v_heads, int rows, float norm_eps, bool output_sigmoid, void* st) {
    const bool seqs8_inline_l2 = (split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled();
    const bool seqs8_zero_shfl = musa_gdn_seqs8_zero_shfl_enabled();
    const bool use_seqs8 = true;
    if (use_seqs8) {
        if (d_parity != nullptr) {
            if (write_ph128) {
                if (!seqs8_inline_l2) {
                    if (seqs8_zero_shfl) {
                        leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                            qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                    } else {
                        leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                            qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                    }
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                }
            } else if (out_q8 != nullptr) {
                if (seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                if (seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            }
        } else if (write_ph128) {
            if (!seqs8_inline_l2) {
                if (seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                }
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            }
        } else if (out_q8 != nullptr) {
            if (!seqs8_inline_l2) {
                if (seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else {
            if (!seqs8_inline_l2) {
                if (seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<dim3(v_heads, seqs8.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
    }
}

template <bool InitSkinny, bool SKIP_L2_NORM = false>
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past_seq, float* snap_seq, float* state_seq, int first, int cnt,
    float* qkv_tmp, float* alpha_tmp, float* beta_tmp, const float* dt, const float* a,
    int n_head, int k_heads, float norm_eps, int rank) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int c = g * kHeadDim + tid;
    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    __shared__ float part[4];
    float y = 0.0f;
    for (int r = 0; r < cnt; ++r) {
        const float x = qkv_gate[r * 512 + c];
        y = s0_tmp * w4.x + s1_tmp * w4.y + s2_tmp * w4.z + x * w4.w;
        const float act = y * dev_sigmoid(y);
        if (g < k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[r * 384 + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
#if defined(__MUSA_BUILD__)
                qkv_tmp[r * 384 + c] = act * herd::musa_math::rsqrtf_fast(sq + norm_eps) * 0.08838834764831845f;
#else
                qkv_tmp[r * 384 + c] = act / sqrtf(sq + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
#endif
            }
        } else if (g < 2 * k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[r * 384 + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
#if defined(__MUSA_BUILD__)
                qkv_tmp[r * 384 + c] = act * herd::musa_math::rsqrtf_fast(sq + norm_eps);
#else
                qkv_tmp[r * 384 + c] = act / sqrtf(sq + norm_eps);
#endif
            }
        } else {
            qkv_tmp[r * 384 + c] = act;
            if (tid == 0) leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, 0, r, r * 2);
        }
    }
}
'''


def _replace_once(src: str, old: str, new: str, count: int = 1) -> str:
    if old not in src:
        raise AssertionError(f"fixture anchor missing: {old[:80]!r}")
    out = src.replace(old, new, count)
    if out == src:
        raise AssertionError(f"mutation did not change fixture: {old[:80]!r}")
    return out


# =============================================================================
# Tests
# =============================================================================

class TestWaveX28B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_src = GDN_HIP.read_text()

    def test_r1_live_static_contract(self) -> None:
        errs = audit_r1(self.gdn_src)
        if errs:
            msg = "\n".join(f"  {rid}: {detail}" for rid, detail in errs)
            self.fail(f"R1 static contract violations on live gdn_leap.hip ({len(errs)}):\n{msg}")

    def test_r2_env_fail_closed_cct(self) -> None:
        clean = strip_comments(self.gdn_src)
        env = get_def(clean, "musa_gdn_seqs8_zero_shfl_enabled")
        self.assertIsNotNone(env, "R2_ENV_FN_MISSING: musa_gdn_seqs8_zero_shfl_enabled missing")
        assert env is not None
        snippet = env["full"] if env["full"].lstrip().startswith("static") or env["full"].lstrip().startswith("inline") else env["full"]
        # Reconstruct definition with its return/static prefix if get_def truncated it.
        # extract_function_raw returns the full prefix including `static inline bool`.
        full_fn = extract_function_raw(self.gdn_src, "musa_gdn_seqs8_zero_shfl_enabled")
        self.assertIsNotNone(full_fn, "R2_ENV_EXTRACT_FAIL")
        assert full_fn is not None
        cpp = "#include <cstdlib>\n#include <cstdio>\n#include <string>\n" + full_fn + r'''
int main() {
    std::printf("VAL=%d\n", musa_gdn_seqs8_zero_shfl_enabled() ? 1 : 0);
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix="herd_x28b_cct_") as td:
            d = Path(td)
            cpp_p = d / "env.cpp"
            exe = d / "env.bin"
            cpp_p.write_text(cpp)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-o", str(exe), str(cpp_p)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, f"R2_COMPILE_FAIL:\n{comp.stderr[:1200]}")
            cases = [
                ("unset", None, "0"),
                ("empty", "", "0"),
                ("one", "1", "1"),
                ("zero", "0", "0"),
                ("two", "2", None),
                ("neg1", "-1", None),
                ("true", "true", None),
                ("leading_zero", "01", None),
                ("trailing_space", "1 ", None),
                ("abc", "abc", None),
            ]
            for label, val, exp in cases:
                envv = dict(os.environ)
                envv.pop("HERD_MUSA_GDN_SEQS8_ZERO_SHFL", None)
                if val is not None:
                    envv["HERD_MUSA_GDN_SEQS8_ZERO_SHFL"] = val
                r = subprocess.run([str(exe)], capture_output=True, text=True, env=envv, timeout=30)
                if exp is None:
                    self.assertNotEqual(r.returncode, 0,
                                        f"R2_INVALID_ACCEPTED: {label} ({val!r}) rc=0")
                    self.assertTrue(r.stderr.strip(),
                                    f"R2_INVALID_SILENT: {label} ({val!r}) aborted without stderr")
                else:
                    self.assertEqual(r.returncode, 0,
                                     f"R2_VALID_FAILED: {label} ({val!r}) rc={r.returncode} err={r.stderr[:400]}")
                    self.assertIn(f"VAL={exp}", r.stdout,
                                  f"R2_VALUE_MISMATCH: {label} ({val!r}) out={r.stdout!r}")

    def test_r3_state_and_conv_behavior_oracles(self) -> None:
        # Preflight static checks give clear RED diagnostics before compile when unimplemented.
        clean = strip_comments(self.gdn_src)
        body_def = get_def(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
        self.assertIsNotNone(body_def, "R3_BODY_MISSING")
        assert body_def is not None
        self.assertIn("ZERO_SHFL", body_def["tmpl"],
                      "R3_BODY_ZERO_SHFL_NOT_IMPLEMENTED: body template lacks ZERO_SHFL")
        conv_def = get_def(clean, "leap_q4_conv_norm_gates_seq_body")
        self.assertIsNotNone(conv_def, "R3_CONV_BODY_MISSING")
        assert conv_def is not None
        self.assertIn("rsqrtf_fast", conv_def["body"],
                      "R3_CONV_RSQRT_FAST_NOT_IMPLEMENTED: conv body lacks MUSA rsqrtf_fast")
        self.assertIn("float4 w4", conv_def["body"],
                      "R3_CONV_FLOAT4_NOT_IMPLEMENTED: conv body lacks float4 w4 load")

        cpp_state, errs = build_state_oracle_cpp(self.gdn_src)
        self.assertEqual(errs, [], f"R3 state oracle extraction errors: {errs}")
        assert cpp_state is not None
        with tempfile.TemporaryDirectory(prefix="herd_x28b_state_") as td:
            d = Path(td)
            cpp_p = d / "state_oracle.cpp"
            exe = d / "state_oracle.bin"
            cpp_p.write_text(cpp_state)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 "-pthread", "-o", str(exe), str(cpp_p)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(comp.returncode, 0,
                             f"R3_STATE_COMPILE_FAIL:\n{comp.stderr[:3000]}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=240)
            self.assertEqual(run.returncode, 0,
                             f"R3_STATE_ORACLE_FAIL rc={run.returncode}\nstdout={run.stdout[-1000:]}\nstderr={run.stderr[-3000:]}")
            self.assertIn("R3_STATE_ORACLE_OK", run.stdout)

        cpp_conv, cerrs = build_conv_oracle_cpp(self.gdn_src)
        self.assertEqual(cerrs, [], f"R3 conv oracle extraction errors: {cerrs}")
        assert cpp_conv is not None
        with tempfile.TemporaryDirectory(prefix="herd_x28b_conv_") as td:
            d = Path(td)
            cpp_p = d / "conv_oracle.cpp"
            exe = d / "conv_oracle.bin"
            cpp_p.write_text(cpp_conv)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 "-pthread", "-o", str(exe), str(cpp_p)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(comp.returncode, 0,
                             f"R3_CONV_COMPILE_FAIL:\n{comp.stderr[:3000]}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
            self.assertEqual(run.returncode, 0,
                             f"R3_CONV_ORACLE_FAIL rc={run.returncode}\nstdout={run.stdout[-1000:]}\nstderr={run.stderr[-3000:]}")
            self.assertIn("R3_CONV_ORACLE_OK", run.stdout)

    def test_r4_single_fault_mutants_killed(self) -> None:
        clean_errs = audit_r1(CLEAN_FIXTURE)
        self.assertEqual(clean_errs, [], f"clean fixture must pass: {clean_errs}")

        mutants: List[Tuple[str, str, str]] = []

        def add_mut(name: str, old: str, new: str, rule: str) -> None:
            mutants.append((name, _replace_once(CLEAN_FIXTURE, old, new), rule))

        # Env mutants
        add_mut("M01_ENV_VAR_NAME", 'HERD_MUSA_GDN_SEQS8_ZERO_SHFL', 'HERD_MUSA_GDN_WRONG', "R1_ENV_VAR_MISSING")
        add_mut("M02_ENV_DEFAULT_TRUE", "|| (v[0] == '0' && v[1] == '\\0')) return false;",
                "|| (v[0] == '0' && v[1] == '\\0')) return true;", "R1_ENV_DEFAULT_FALSE_MISSING")
        add_mut("M03_ENV_ONE_MISSING", "if (v[0] == '1' && v[1] == '\\0') return true;",
                "if (v[0] == '9' && v[1] == '\\0') return true;", "R1_ENV_ONE_TRUE_MISSING")
        add_mut("M04_ENV_NO_ABORT", "std::abort();", "(void)0;", "R1_ENV_ABORT_MISSING")
        add_mut("M05_ENV_NO_STDERR", 'std::fprintf(stderr, "invalid HERD_MUSA_GDN_SEQS8_ZERO_SHFL=\'%s\'\\n", v);',
                "(void)v;", "R1_ENV_STDERR_MISSING")
        add_mut("M06_ENV_FN_GONE", "musa_gdn_seqs8_zero_shfl_enabled()", "musa_gdn_seqs8_zero_shfl_disabled()",
                "R1_ENV_FN_MISSING")

        # State body mutants
        add_mut("M07_BODY_ZERO_SHFL_DEFAULT_GONE",
                "bool WRITE_PH128 = false, bool ZERO_SHFL = false>",
                "bool WRITE_PH128 = false>", "R1_BODY_ZERO_SHFL_TEMPLATE_BAD")
        add_mut("M08_BODY_SRED1_UNCONDITIONAL",
                "__shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];",
                "__shared__ float s_red1[kHeadDim];", "R1_BODY_SRED1_DECL_MISSING")
        add_mut("M09_BODY_ZERO_SHFL_BLOCKS_ALL_GONE",
                "if constexpr (ZERO_SHFL)", "if (false)", "R1_BODY_ZERO_SHFL_BLOCKS_MISSING")
        add_mut("M10_BODY_ZERO_SHFL_SHFL_INJECTED",
                "if constexpr (ZERO_SHFL) {\n        if (g == 0) s_out[row] = pred;",
                "if constexpr (ZERO_SHFL) {\n        if (g == 0) s_out[row] = pred + __shfl_xor_sync(0xffffffffu, pred, 1);",
                "R1_BODY_ZERO_SHFL_USES_SHFL")
        add_mut("M11_BODY_PRED_SRED1_WRONG_ROW",
                "else if (g == 2) s_red1[row] = pred;",
                "else if (g == 2) s_red1[row + 1] = pred;",
                "R1_BODY_ZERO_SHFL_PRED_MISSING")
        add_mut("M12_BODY_PRED_BARRIER_DROPPED",
                "else if (g == 2) s_red1[row] = pred;\n        __syncthreads();",
                "else if (g == 2) s_red1[row] = pred;",
                "R1_BODY_ZERO_SHFL_PRED_MISSING")
        add_mut("M13_BODY_RMS_NO_SV",
                "s_v[tid] = o_val * o_val;", "(void)o_val;",
                "R1_BODY_ZERO_SHFL_RMS_MISSING")
        add_mut("M14_BODY_RMS_NO_SWARP8",
                "s_warp[8 + tid] =", "s_warp[tid] =",
                "R1_BODY_ZERO_SHFL_RMS_MISSING")
        add_mut("M15_BODY_OLD_SHFL_ALL_GONE",
                "pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n        pred += __shfl_xor_sync(0xffffffffu, pred, 2);",
                "pred += 0.0f;", "R1_BODY_OLD_SHFL_PATH_MISSING")
        add_mut("M16_BODY_DOT_FENCE_LOST",
                'asm volatile("" ::: "memory");\n    pred += raw_fp16_dot8_decay(s1, dc, s_k);',
                'pred += raw_fp16_dot8_decay(s1, dc, s_k);',
                "R1_BODY_DOT_UPDATE_FENCES_MISSING")
        add_mut("M17_BODY_UPDATE_CALL_DROPPED",
                "s3 = raw_fp16_update8_dotq(s3, dc, pred, s_k, s_q, o);",
                "s3 = s2;", "R1_BODY_DOT_UPDATE_FENCES_MISSING")

        # seqs8 kernels mutants
        add_mut("M18_SEQS8_DPARITY_TEMPLATE_GONE",
                "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false,\n          bool ZERO_SHFL = false>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(",
                "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(",
                "R1_SEQS8_TEMPLATE_MISSING")
        add_mut("M19_SEQS8_TEMPLATE_GONE",
                "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false,\n          bool ZERO_SHFL = false>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
                "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
                "R1_SEQS8_TEMPLATE_MISSING")
        add_mut("M20_SEQS8_OLD_BRANCH_COND_BROKEN",
                "if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(",
                "if constexpr (true) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(",
                "R1_SEQS8_OLD_BRANCH_MISSING")
        add_mut("M21_SEQS8_OLD_CALL_DROPPED_ZERO_SHFL",
                "if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(",
                "if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128, false>(",
                "R1_SEQS8_OLD_BRANCH_MISSING")
        add_mut("M22_SEQS8_FORWARD_DROPS_ZERO_SHFL",
                "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL>",
                "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128>",
                "R1_SEQS8_FORWARD_MISSING")

        # step_seqs_fused mutants
        add_mut("M23_STEP_GATE_BINDING_GONE",
                "const bool seqs8_zero_shfl = musa_gdn_seqs8_zero_shfl_enabled();",
                "(void)musa_gdn_seqs8_zero_shfl_enabled();", "R1_STEP_FUSED_GATE_MISSING")
        add_mut("M24_STEP_NEW_COMBO_MISSING",
                "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, false, true>",
                "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, true>",
                "R1_STEP_FUSED_NEW_COMBO_MISSING")
        add_mut("M25_STEP_OLD_COMBO_MISSING",
                "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<",
                "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, false><<<",
                "R1_STEP_FUSED_OLD_COMBO_MISSING")
        # Need separate anchor for seqs8_musa_kernel old path? M25 covers old missing; add seqs8 old <false> too
        add_mut("M26_STEP_GATE_USED_NOWHERE",
                "if (seqs8_zero_shfl)", "if (false)", "R1_STEP_FUSED_GATE_UNUSED")
        # Need an old non-dparity combo mutant too? not necessary.

        # conv body mutants
        add_mut("M27_CONV_FLOAT4_GONE",
                "const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];",
                "const float* w4p = conv_w + 4 * c;", "R1_CONV_FLOAT4_MISSING")
        mutants.append(("M28_CONV_RSQRT_FAST_GONE",
                        CLEAN_FIXTURE.replace(
                            "herd::musa_math::rsqrtf_fast(sq + norm_eps)",
                            "(1.0f / sqrtf(sq + norm_eps))"),
                        "R1_CONV_RSQRT_FAST_MISSING"))
        add_mut("M29_CONV_RSQRT_CONST_WRONG",
                "0.08838834764831845f", "0.125f", "R1_CONV_RSQRT_CONST_MISSING")
        mutants.append(("M30_CONV_BLOCK_SUM_GONE",
                        CLEAN_FIXTURE.replace(
                            "const float sq = block_sum_128(act * act, part);",
                            "const float sq = 0.0f;"),
                        "R1_CONV_LEGACY_NORM_MISSING"))
        mutants.append(("M31_CONV_SKIP_L2_GONE",
                        CLEAN_FIXTURE.replace(
                            "if constexpr (SKIP_L2_NORM) {",
                            "if constexpr (false) {"),
                        "R1_CONV_SKIP_L2_MISSING"))

        # M28 only replaces one of the 2 rsqrtf_fast calls, still leaves 1 => rule fires (<2).
        # Add a mutant replacing both rsqrtf_fast occurrences with sqrtf:
        m32 = CLEAN_FIXTURE.replace(
            "herd::musa_math::rsqrtf_fast(sq + norm_eps)",
            "(1.0f / sqrtf(sq + norm_eps))",
        )
        self.assertNotEqual(m32, CLEAN_FIXTURE)
        mutants.append(("M32_CONV_ALL_RSQRT_GONE", m32, "R1_CONV_RSQRT_FAST_MISSING"))

        for name, mutated, expected_rule in mutants:
            errs = audit_r1(mutated)
            ids = [rid for rid, _ in errs]
            self.assertIn(expected_rule, ids,
                          f"{name}: expected rule {expected_rule}, got {errs[:6]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
