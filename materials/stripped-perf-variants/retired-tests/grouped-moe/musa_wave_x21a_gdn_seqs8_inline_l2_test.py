#!/usr/bin/env python3
"""Wave X21-A independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Covers `n=16` GDN `seqs8[_dparity]` `INLINE_L2_QK` + `conv_norm_gates_seqs8[_dparity]` `SKIP_L2_NORM`:
  R1  Static contract audit on gdn_leap.hip:
      - fail-closed `musa_gdn_seqs8_inline_l2_enabled()` (`HERD_MUSA_GDN_SEQS8_INLINE_L2`);
      - `leap_q4_conv_norm_gates_seq_body<..., bool SKIP_L2_NORM = false>` skips
        `block_sum_128`/`sqrtf`/division in `if constexpr (SKIP_L2_NORM)` while preserving
        `past/snap` and `v/alpha/beta`;
      - legacy non-template `seqs8` / `seqs8_dparity` conv kernels preserved unchanged;
      - new `seqs8_nol2` / `seqs8_dparity_nol2` kernels call `body<false, true>` and
        dparity_nol2 preserves `rows == 2 && alt_past != nullptr` (rows==1 never writes alt bank);
      - `seqs8` / `seqs8_dparity` head kernels gain third template param
        `bool INLINE_L2_QK = false` forwarded as body first arg;
      - `step_seqs_fused` gates `nol2` conv kernels and all 6 `<..., true>` state
        instantiations on `split_mode == 0 && musa_gdn_seqs8_inline_l2_enabled()`,
        preserving old combos when off.
  R2  10-point fail-closed CCT subprocess for `HERD_MUSA_GDN_SEQS8_INLINE_L2`.
  R3  C++20 UBSan end-to-end behavioral oracle: 8 slots mixed rows in {1,2} x 3-state
      d_parity (nullptr / ptr parity 0 / ptr parity 1), checking past/snap and alpha/beta
      bitwise 0-ULP, normalized q/k error < 1e-5, rows==1 parity1 alt untouched, and
      mismatched SKIP_L2_NORM / INLINE_L2_QK counterexamples caught.
  R4  17 single-fault mutants on a clean canonical fixture, each killed by its exact rule id.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"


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
    """Return (pos, definition_text) for actual function definitions named `name`."""
    clean = strip_comments(src)
    res: List[Tuple[int, str]] = []
    n = len(clean)
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        pos = m.start()
        before = clean[:pos].rstrip()
        if before and before[-1] in ("(", "!", "=", ",", "?", "&&", "||"):
            continue
        open_p = m.end() - 1
        close_p = match_pair(clean, open_p, "(", ")")
        if close_p < 0:
            continue
        k = close_p + 1
        open_b = -1
        while k < n and k < close_p + 700:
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


def extract_env_definition(src: str) -> Optional[str]:
    clean = strip_comments(src)
    m = re.search(
        r"(?:static\s+)?(?:inline\s+)?bool\s+musa_gdn_seqs8_inline_l2_enabled\s*"
        r"\([^)]*\)\s*(?:noexcept\s*)?\{",
        clean,
    )
    if not m:
        return None
    open_b = m.end() - 1
    close_b = match_pair(clean, open_b, "{", "}")
    if close_b < 0:
        return None
    return clean[m.start():close_b + 1]


GATE_EXPR = (
    r"(?:split_mode\s*==\s*0\s*\)?\s*&&\s*musa_gdn_seqs8_inline_l2_enabled\s*\(\s*\)"
    r"|musa_gdn_seqs8_inline_l2_enabled\s*\(\s*\)\s*&&\s*\(?\s*split_mode\s*==\s*0)"
)


def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    # --- fail-closed env switch ---
    env_defs = find_defs(clean, "musa_gdn_seqs8_inline_l2_enabled")
    if not env_defs:
        errs.append(("R1_ENV_FN_MISSING", "musa_gdn_seqs8_inline_l2_enabled missing"))
    else:
        ebody = env_defs[0][1]
        if "HERD_MUSA_GDN_SEQS8_INLINE_L2" not in ebody:
            errs.append(("R1_ENV_VAR_MISSING", "missing HERD_MUSA_GDN_SEQS8_INLINE_L2 env var"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", ebody):
            errs.append(("R1_ENV_FAIL_CLOSED_MISSING", "illegal env must abort fail-closed"))
        has_default_false = (
            re.search(r"if\s*\(\s*!v[^;]*\)\s*return\s+false\s*;", ebody, re.S) is not None
            and re.search(r"v\[0\]\s*==\s*'0'[^;]*return\s+false\s*;", ebody, re.S) is not None
        )
        has_one_true = re.search(r"v\[0\]\s*==\s*'1'[^;]*return\s+true\s*;", ebody, re.S) is not None
        if not (has_default_false and has_one_true):
            errs.append(("R1_ENV_DEFAULT_MISSING", "env must treat unset/''/'0' as false and '1' as true"))

    # --- conv_norm_gates_seq_body SKIP_L2_NORM ---
    bdefs = find_defs(clean, "leap_q4_conv_norm_gates_seq_body")
    if not bdefs:
        errs.append(("R1_BODY_MISSING", "leap_q4_conv_norm_gates_seq_body missing"))
    else:
        bpos, bsrc = bdefs[0]
        tmpl = find_template_before(clean, bpos)
        if not tmpl or not re.search(r"\b(?:bool\s+)?SKIP_L2_NORM\s*=\s*false\b", tmpl):
            errs.append(("R1_BODY_SKIP_TEMPLATE_MISSING",
                         "body template must have bool SKIP_L2_NORM = false"))
        skip_blocks: List[str] = []
        for m in re.finditer(r"if\s+constexpr\s*\(\s*SKIP_L2_NORM\s*\)", bsrc):
            ob = bsrc.find("{", m.end() - 1)
            if ob >= 0:
                cb = match_pair(bsrc, ob, "{", "}")
                if cb > ob:
                    skip_blocks.append(bsrc[ob:cb + 1])
        if not skip_blocks:
            errs.append(("R1_BODY_SKIP_BRANCH_MISSING",
                         "missing if constexpr (SKIP_L2_NORM) branch in conv body"))
        else:
            for blk in skip_blocks:
                if "block_sum_128" in blk or "sqrtf" in blk:
                    errs.append(("R1_BODY_SKIP_STILL_NORMALIZES",
                                 "SKIP_L2_NORM branch must skip block_sum_128/sqrtf/division"))
            if not any(re.search(r"qkv_tmp\s*\[\s*row\s*\*\s*conv_dim\s*\+\s*c\s*\]\s*=\s*act\s*;", blk)
                       for blk in skip_blocks):
                errs.append(("R1_BODY_SKIP_WRITE_MISSING",
                             "SKIP_L2_NORM branch must write qkv_tmp[row * conv_dim + c] = act"))
        if bsrc.count("block_sum_128") < 1 or "sqrtf" not in bsrc:
            errs.append(("R1_BODY_OLD_NORM_MISSING", "old non-skip norm path must be preserved"))
        if not (re.search(r"if\s*\(\s*r\s*==\s*0\s*&&\s*snap_seq\s*\)", bsrc)
                and "leap_gdn_gate_from" in bsrc and re.search(r"p\[0\]\s*=\s*s0\s*;", bsrc)):
            errs.append(("R1_BODY_GATE_OR_SNAP_MISSING",
                         "past/snap and v/alpha/beta gate path must be preserved"))

    # --- legacy non-template seqs8 conv kernels preserved ---
    for lname in ("leap_q4_conv_norm_gates_seqs8_kernel",
                  "leap_q4_conv_norm_gates_seqs8_dparity_kernel"):
        ldefs = find_defs(clean, lname)
        if not ldefs:
            errs.append(("R1_LEGACY_SEQS8_CONV_MISSING", f"{lname} missing"))
        else:
            lsrc = ldefs[0][1]
            if re.search(r"leap_q4_conv_norm_gates_seq_body\s*<\s*false\s*,\s*true\s*>", lsrc) or \
               "SKIP_L2_NORM" in lsrc:
                errs.append(("R1_LEGACY_SEQS8_CONV_CHANGED",
                             f"{lname} must stay non-skip (old path preserved)"))

    # --- new nol2 conv kernels ---
    nol2_names = ("leap_q4_conv_norm_gates_seqs8_nol2_kernel",
                  "leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel")
    for nname in nol2_names:
        ndefs = find_defs(clean, nname)
        if not ndefs:
            errs.append(("R1_NOL2_KERNELS_MISSING", f"{nname} missing"))
            continue
        nsrc = ndefs[0][1]
        if not re.search(r"leap_q4_conv_norm_gates_seq_body\s*<\s*false\s*,\s*true\s*>", nsrc):
            errs.append(("R1_NOL2_WRONG_TEMPLATE", f"{nname} must call body<false, true>"))
        if nname.endswith("dparity_nol2_kernel"):
            if not re.search(r"d_parity\s*\[\s*seq\s*\]\s*!=\s*0u", nsrc):
                errs.append(("R1_DPARITY_NOL2_FLIP_MISSING",
                             "dparity_nol2 must flip banks from d_parity[seq]"))
            if not re.search(r"rows\s*==\s*2\s*&&\s*alt_past\s*!=\s*nullptr", nsrc):
                errs.append(("R1_DPARITY_NOL2_GUARD_MISSING",
                             "dparity_nol2 snap_past must guard rows == 2 && alt_past != nullptr"))

    # --- seqs8 head kernels INLINE_L2_QK template param + body forwarding ---
    head_bases = ("leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
                  "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel")
    for hname in head_bases:
        hdefs = find_defs(clean, hname)
        if not hdefs:
            errs.append(("R1_SEQS8_HEAD_MISSING", f"{hname} missing"))
            continue
        hpos, hsrc = hdefs[0]
        htmpl = find_template_before(clean, hpos)
        if not htmpl or not re.search(
            r"bool\s+WRITE_Q8\s*=\s*true\s*,\s*bool\s+WRITE_PH128\s*=\s*false\s*,\s*"
            r"bool\s+INLINE_L2_QK\s*=\s*false",
            htmpl,
        ):
            errs.append(("R1_SEQS8_HEAD_TEMPLATE_MISSING",
                         f"{hname} template must add bool INLINE_L2_QK = false"))
        if not re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<\s*INLINE_L2_QK\s*,", hsrc):
            errs.append(("R1_SEQS8_BODY_HARDCODED_FALSE",
                         f"{hname} body call must forward INLINE_L2_QK, not hardcode false"))

    # --- step_seqs_fused gated dispatch ---
    sf_defs = find_defs(clean, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    if not sf_defs:
        errs.append(("R1_STEP_FUSED_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused missing"))
    else:
        step_src = sf_defs[0][1]
        if not re.search(GATE_EXPR, step_src):
            errs.append(("R1_DISPATCH_GATE_MISSING",
                         "use_seqs8 dispatch must be gated by split_mode == 0 && "
                         "musa_gdn_seqs8_inline_l2_enabled()"))
        use8_parts: List[str] = []
        for m_use8 in re.finditer(r"else\s+if\s*\(\s*use_seqs8\s*\)", step_src):
            ob = step_src.find("{", m_use8.end())
            cb = match_pair(step_src, ob, "{", "}") if ob >= 0 else -1
            if cb > ob:
                use8_parts.append(step_src[ob:cb + 1])
        use8 = "\n".join(use8_parts) if use8_parts else step_src

        m_var = re.search(r"\bbool\s+(\w+)\s*=\s*[^;]*" + GATE_EXPR, step_src)
        varname = m_var.group(1) if m_var else None

        def has_gate_use(part: str) -> bool:
            if varname is not None:
                return bool(re.search(r"if\s*\(\s*" + re.escape(varname) + r"\s*\)", part))
            return bool(re.search(r"if\s*\([^)]*" + GATE_EXPR, part))

        gate_checked_parts = 0
        for part in use8_parts or [step_src]:
            if any(n in part for n in nol2_names) or any(b + "<" in part for b in head_bases):
                gate_checked_parts += 1
                if not has_gate_use(part):
                    errs.append(("R1_DISPATCH_GATE_UNUSED",
                                 f"use_seqs8 branch does not guard inline-L2 dispatch with if ({varname or 'gate'})"))
        if gate_checked_parts == 0 and not has_gate_use(step_src):
            errs.append(("R1_DISPATCH_GATE_UNUSED",
                         "use_seqs8 branch must branch on split_mode==0 && enabled()"))

        for nname in nol2_names:
            if not re.search(r"\b" + re.escape(nname) + r"\b", use8):
                errs.append(("R1_DISPATCH_NOL2_CONV_MISSING", f"use_seqs8 missing dispatch of {nname}"))
        for oname in ("leap_q4_conv_norm_gates_seqs8_kernel",
                      "leap_q4_conv_norm_gates_seqs8_dparity_kernel"):
            if not re.search(r"\b" + re.escape(oname) + r"\b", use8):
                errs.append(("R1_DISPATCH_OLD_CONV_MISSING", f"use_seqs8 missing old dispatch of {oname}"))

        true_combos = [("false", "true", "true"), ("true", "false", "true"), ("false", "false", "true")]
        old_pats_by_base = {
            "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel": (
                r"<\s*false\s*,\s*true\s*>", r"<\s*true\s*>", r"<\s*false\s*>"),
            "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel": (
                r"<\s*false\s*,\s*true\s*>", r"<\s*true\s*,\s*false\s*>", r"<\s*false\s*,\s*false\s*>"),
        }
        for base in head_bases:
            for a, b, c in true_combos:
                pat = r"\b" + base + r"\s*<\s*" + a + r"\s*,\s*" + b + r"\s*,\s*" + c + r"\s*>"
                if not re.search(pat, use8):
                    errs.append(("R1_DISPATCH_STATE_TEMPLATE_MISSING",
                                 f"use_seqs8 missing inline-L2 dispatch {base}<{a},{b},{c}>"))
            for pat in old_pats_by_base[base]:
                if not re.search(r"\b" + base + r"\s*" + pat, use8):
                    errs.append(("R1_DISPATCH_OLD_PATH_MISSING",
                                 f"use_seqs8 missing old non-inline dispatch {base}{pat}"))
    return errs


def compile_and_run_cpp(src: str, tag: str) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x21a_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=90,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)
        return run.returncode, run.stdout, run.stderr


def compile_binary(src: str, tag: str) -> Tuple[Optional[Path], str, str, tempfile.TemporaryDirectory]:
    td = tempfile.TemporaryDirectory(prefix="herd_x21a_cct_")
    d = Path(td.name)
    cpp = d / f"{tag}.cpp"
    exe = d / f"{tag}.bin"
    cpp.write_text(src)
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-o", str(exe), str(cpp)],
        capture_output=True, text=True, timeout=90,
    )
    if comp.returncode != 0:
        return None, comp.stdout, comp.stderr, td
    return exe, "", "", td


# =============================================================================
# R3 C++20 UBSan behavioral oracle
# =============================================================================

ORACLE_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int kHeadDim = 128;
static constexpr int kHeads = 2;
static constexpr int kVHeads = 2;
static constexpr int kConvHeads = 2 * kHeads + kVHeads;
static constexpr int kConvDim = kConvHeads * kHeadDim;
static constexpr int kSlots = 8;
static constexpr float kInvSqrt128 = 0.08838834764831845f;
static constexpr float kEps = 1e-5f;

static inline float sigmoid_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

struct ConvOut {
    std::vector<float> raw;
    std::vector<float> alpha;
    std::vector<float> beta;
};

[[gnu::noinline]] static void run_conv(const float* past_cur, float* past_cur_out,
                                       float* snap_out, const float* qkv_gate,
                                       int rows, const float* beta_alpha,
                                       const float* conv_w, const float* dt, const float* a,
                                       bool normalize_qk, ConvOut& out) {
    out.raw.assign(size_t(rows) * size_t(kConvDim), 0.0f);
    out.alpha.assign(size_t(rows) * size_t(kVHeads), 0.0f);
    out.beta.assign(size_t(rows) * size_t(kVHeads), 0.0f);
    std::vector<float> hist(size_t(kConvDim) * 3);
    std::memcpy(hist.data(), past_cur, hist.size() * sizeof(float));
    for (int c = 0; c < kConvDim; ++c) {
        float* p = hist.data() + size_t(c) * 3;
        const float* w = conv_w + size_t(c) * 4;
        float s0 = p[0], s1 = p[1], s2 = p[2];
        for (int r = 0; r < rows; ++r) {
            const size_t row = static_cast<size_t>(r);
            const float x = qkv_gate[row * size_t(kConvDim) + size_t(c)];
            const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
            const float act = y * sigmoid_exact(y);
            s0 = s1;
            s1 = s2;
            s2 = x;
            if (r == 0 && snap_out != nullptr) {
                float* ps = snap_out + size_t(c) * 3;
                ps[0] = s0;
                ps[1] = s1;
                ps[2] = s2;
            }
            out.raw[row * size_t(kConvDim) + size_t(c)] = act;
        }
        p[0] = s0;
        p[1] = s1;
        p[2] = s2;
    }
    std::memcpy(past_cur_out, hist.data(), hist.size() * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < kVHeads; ++h) {
            const float b = beta_alpha[size_t(r) * (2 * kVHeads) + size_t(h)];
            const float sb = sigmoid_exact(b);
            out.beta[size_t(r) * kVHeads + size_t(h)] = sb;
            out.alpha[size_t(r) * kVHeads + size_t(h)] = expf(dt[h] * sb) * a[h];
        }
    }
    if (normalize_qk) {
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < 2 * kHeads; ++g) {
                const size_t base = size_t(r) * kConvDim + size_t(g) * kHeadDim;
                float sq = 0.0f;
                for (int i = 0; i < kHeadDim; ++i) {
                    const float v = out.raw[base + size_t(i)];
                    sq += v * v;
                }
                const float denom = sqrtf(sq + kEps);
                for (int i = 0; i < kHeadDim; ++i) {
                    const float v = out.raw[base + size_t(i)] / denom;
                    out.raw[base + size_t(i)] = (g < kHeads) ? (v * kInvSqrt128) : v;
                }
            }
        }
    }
}

static float warp_shfl_sum128(const float* x) {
    float s[4];
    for (int w = 0; w < 4; ++w) {
        float v[32];
        for (int i = 0; i < 32; ++i) {
            const float q = x[w * 32 + i];
            v[i] = q * q;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float nv[32];
            for (int i = 0; i < 32; ++i) nv[i] = v[i] + v[i ^ off];
            std::memcpy(v, nv, sizeof(v));
        }
        s[w] = v[0];
    }
    return (s[0] + s[1]) + (s[2] + s[3]);
}

static void inline_norm_qk(const float* raw, int rows, std::vector<float>& out) {
    out.assign(size_t(rows) * size_t(kConvDim), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* src_row = raw + size_t(r) * kConvDim;
        float* dst_row = out.data() + size_t(r) * kConvDim;
        for (int g = 0; g < 2 * kHeads; ++g) {
            const float* src = src_row + size_t(g) * kHeadDim;
            float* dst = dst_row + size_t(g) * kHeadDim;
            const float sq = warp_shfl_sum128(src);
            const float ss = rsqrtf(sq + kEps);
            for (int i = 0; i < kHeadDim; ++i) {
                dst[i] = (g < kHeads) ? (src[i] * ss * kInvSqrt128) : (src[i] * ss);
            }
        }
        for (int c = 2 * kHeads * kHeadDim; c < kConvDim; ++c) dst_row[c] = src_row[c];
    }
}

int main() {
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() -> uint32_t {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto nextf = [&]() -> float {
        const uint32_t r = rnd();
        const int mode = int(r % 7u);
        if (mode == 0) return 0.0f;
        if (mode == 1) return 1e-20f;
        if (mode == 2) return -1e-20f;
        float v = (float(int32_t(r)) / 2147483648.0f) * 3.0f;
        if (mode == 3) v *= 10.0f;
        return v;
    };
    const int rows_pattern[2][kSlots] = {
        {1, 2, 1, 2, 1, 2, 1, 2},
        {2, 1, 2, 1, 2, 2, 1, 1},
    };
    int total_slots = 0, rows1 = 0, rows2 = 0, parity0 = 0, parity1 = 0, null_slots = 0;
    int bitwise_checks = 0;
    float max_qk_err = 0.0f;
    float witness_skip_noinline = 0.0f;
    float witness_double_norm = 0.0f;
    for (int beat = 0; beat < 8; ++beat) {
        for (int ptr_mode = 0; ptr_mode < 2; ++ptr_mode) {
            for (int s = 0; s < kSlots; ++s) {
                const int rows = rows_pattern[beat & 1][s];
                const int parity = ((beat * 7 + s * 5 + 3) & 1);
                std::vector<float> bank0_init(size_t(kConvDim) * 3);
                std::vector<float> bank1_init(size_t(kConvDim) * 3);
                for (auto& v : bank0_init) v = nextf();
                for (auto& v : bank1_init) v = nextf();
                std::vector<float> qkv_gate(size_t(rows) * kConvDim);
                for (auto& v : qkv_gate) v = nextf();
                std::vector<float> beta_alpha(size_t(rows) * 2 * kVHeads);
                for (auto& v : beta_alpha) v = nextf();
                std::vector<float> conv_w(size_t(kConvDim) * 4);
                for (auto& v : conv_w) v = nextf();
                float dt[kVHeads], a[kVHeads];
                for (int h = 0; h < kVHeads; ++h) {
                    dt[h] = nextf();
                    a[h] = nextf();
                }
                std::vector<float> old_b0 = bank0_init, old_b1 = bank1_init;
                std::vector<float> new_b0 = bank0_init, new_b1 = bank1_init;
                float* old_cur = nullptr;
                float* old_snap = nullptr;
                float* new_cur = nullptr;
                float* new_snap = nullptr;
                float* alt_ptr = nullptr;
                std::vector<float> alt_before;
                if (ptr_mode == 0) {
                    old_cur = old_b0.data();
                    old_snap = old_b1.data();
                    new_cur = new_b0.data();
                    new_snap = new_b1.data();
                    ++null_slots;
                } else if (parity == 0) {
                    old_cur = old_b0.data();
                    old_snap = (rows == 2) ? old_b1.data() : nullptr;
                    new_cur = new_b0.data();
                    new_snap = (rows == 2) ? new_b1.data() : nullptr;
                    alt_ptr = new_b1.data();
                    alt_before = new_b1;
                    ++parity0;
                } else {
                    old_cur = old_b1.data();
                    old_snap = (rows == 2) ? old_b0.data() : nullptr;
                    new_cur = new_b1.data();
                    new_snap = (rows == 2) ? new_b0.data() : nullptr;
                    alt_ptr = new_b0.data();
                    alt_before = new_b0;
                    ++parity1;
                }
                ConvOut old_out, new_out;
                run_conv(old_cur, old_cur, old_snap, qkv_gate.data(), rows,
                         beta_alpha.data(), conv_w.data(), dt, a, true, old_out);
                run_conv(new_cur, new_cur, new_snap, qkv_gate.data(), rows,
                         beta_alpha.data(), conv_w.data(), dt, a, false, new_out);
                if (std::memcmp(old_b0.data(), new_b0.data(), old_b0.size() * sizeof(float)) != 0 ||
                    std::memcmp(old_b1.data(), new_b1.data(), old_b1.size() * sizeof(float)) != 0) {
                    std::printf("FAIL_CONV_STATE_MISMATCH beat=%d s=%d ptr=%d parity=%d rows=%d\n",
                                beat, s, ptr_mode, parity, rows);
                    return 1;
                }
                if (ptr_mode == 1 && rows == 1 && alt_ptr != nullptr) {
                    if (std::memcmp(alt_ptr, alt_before.data(), alt_before.size() * sizeof(float)) != 0) {
                        std::printf("FAIL_ROWS1_ALT_MODIFIED beat=%d s=%d parity=%d\n", beat, s, parity);
                        return 1;
                    }
                }
                if (std::memcmp(old_out.alpha.data(), new_out.alpha.data(), old_out.alpha.size() * sizeof(float)) != 0 ||
                    std::memcmp(old_out.beta.data(), new_out.beta.data(), old_out.beta.size() * sizeof(float)) != 0) {
                    std::printf("FAIL_ALPHA_BETA_MISMATCH beat=%d s=%d\n", beat, s);
                    return 1;
                }
                ++bitwise_checks;
                std::vector<float> new_norm;
                inline_norm_qk(new_out.raw.data(), rows, new_norm);
                for (size_t i = 0; i < old_out.raw.size(); ++i) {
                    const float d = fabsf(old_out.raw[i] - new_norm[i]);
                    if (d > max_qk_err) max_qk_err = d;
                }
                if (rows == 1) ++rows1; else ++rows2;
                ++total_slots;
                if (beat == 0 && s == 0 && ptr_mode == 1) {
                    for (int r = 0; r < rows; ++r) {
                        for (int g = 0; g < 2 * kHeads; ++g) {
                            for (int i = 0; i < kHeadDim; ++i) {
                                const size_t idx = size_t(r) * kConvDim + size_t(g) * kHeadDim + size_t(i);
                                const float d1 = fabsf(old_out.raw[idx] - new_out.raw[idx]);
                                if (d1 > witness_skip_noinline) witness_skip_noinline = d1;
                            }
                        }
                    }
                    std::vector<float> dbl;
                    inline_norm_qk(old_out.raw.data(), rows, dbl);
                    for (int r = 0; r < rows; ++r) {
                        for (int g = 0; g < 2 * kHeads; ++g) {
                            for (int i = 0; i < kHeadDim; ++i) {
                                const size_t idx = size_t(r) * kConvDim + size_t(g) * kHeadDim + size_t(i);
                                const float d2 = fabsf(old_out.raw[idx] - dbl[idx]);
                                if (d2 > witness_double_norm) witness_double_norm = d2;
                            }
                        }
                    }
                }
            }
        }
    }
    // Dedicated adversarial double-normalization witness: dominant q/k component maximizes eps drift.
    {
        const int rows = 2;
        std::vector<float> raw(size_t(rows) * kConvDim, 0.0f);
        std::vector<float> normed;
        raw[0] = 100.0f;
        raw[1] = 0.01f;
        raw[kHeadDim] = -50.0f;
        raw[kHeadDim + 2] = 0.02f;
        raw[kConvDim] = 0.0f;
        inline_norm_qk(raw.data(), rows, normed);
        std::vector<float> dbl;
        inline_norm_qk(normed.data(), rows, dbl);
        float d = 0.0f;
        for (size_t i = 0; i < normed.size(); ++i) d = std::max(d, fabsf(normed[i] - dbl[i]));
        if (d > witness_double_norm) witness_double_norm = d;
    }
    if (total_slots == 0 || rows1 == 0 || rows2 == 0 || parity0 == 0 || parity1 == 0 || null_slots == 0) {
        std::printf("FAIL_COVERAGE\n");
        return 1;
    }
    if (!(max_qk_err < 1e-5f)) {
        std::printf("FAIL_QK_ERROR max_err=%.9g\n", max_qk_err);
        return 1;
    }
    if (!(witness_skip_noinline > 1e-2f)) {
        std::printf("FAIL_WEAK_SKIP_NOINLINE_WITNESS err=%.9g\n", witness_skip_noinline);
        return 1;
    }
    if (!(witness_double_norm > 1e-5f)) {
        std::printf("FAIL_WEAK_DOUBLE_NORM_WITNESS err=%.9g\n", witness_double_norm);
        return 1;
    }
    std::printf("X21A_ORACLE_OK slots=%d bitwise=%d rows1=%d rows2=%d parity0=%d parity1=%d "
                "nullptr=%d max_qk_err=%.9g skip_noinline_witness=%.9g double_norm_witness=%.9g\n",
                total_slots, bitwise_checks, rows1, rows2, parity0, parity1, null_slots,
                max_qk_err, witness_skip_noinline, witness_double_norm);
    return 0;
}
'''


# =============================================================================
# R4 clean canonical fixture + single-fault mutants
# =============================================================================

FIXTURE = r'''
static inline bool musa_gdn_seqs8_inline_l2_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "invalid HERD_MUSA_GDN_SEQS8_INLINE_L2='%s'\n", v);
        std::abort();
    }();
    return on;
}

template <bool InitSkinny, bool SKIP_L2_NORM = false>
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past_seq,
    float* __restrict__ snap_seq, float* __restrict__ state_seq,
    int first, int cnt, float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp, float* __restrict__ beta_tmp,
    const float* __restrict__ dt, const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps, int rank) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    const int conv_dim = conv_heads * kHeadDim;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float* w = conv_w + std::size_t(4) * c;
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0;
            ps[1] = s1;
            ps[2] = s2;
        }
        if (g < k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
                qkv_tmp[row * conv_dim + c] = act / sqrtf(sq + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
            }
        } else if (g < 2 * k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
                qkv_tmp[row * conv_dim + c] = act / sqrtf(sq + norm_eps);
            }
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0;
    p[1] = s1;
    p[2] = s2;
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, const SeqConvBatch8 conv8, const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp, float* __restrict__ alpha_tmp, float* __restrict__ beta_tmp,
    const float* __restrict__ dt, const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a,
        n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_dparity_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, const SeqConvBatch8 conv8, const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp, float* __restrict__ alpha_tmp, float* __restrict__ beta_tmp,
    const float* __restrict__ dt, const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
        n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_nol2_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, const SeqConvBatch8 conv8, const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp, float* __restrict__ alpha_tmp, float* __restrict__ beta_tmp,
    const float* __restrict__ dt, const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a,
        n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, const SeqConvBatch8 conv8, const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp, float* __restrict__ alpha_tmp, float* __restrict__ beta_tmp,
    const float* __restrict__ dt, const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
        n_head, k_heads, norm_eps, 0);
}

template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    SeqBatch8 seqs8, float* __restrict__ out, const float* __restrict__ z_base,
    std::size_t z_row_stride, const float* __restrict__ o_norm, void* __restrict__ out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid, int total_rows = 0) {
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* state_base = seq8_state(seqs8, s);
    float* snap_base = seq8_snap(seqs8, s);
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128>(
        qkv, decay, share, state_base, out, z_base, z_row_stride, o_norm, out_q8,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, 1u, first, total_rows);
}

template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    SeqBatch8 seqs8, const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out, const float* __restrict__ z_base,
    std::size_t z_row_stride, const float* __restrict__ o_norm, void* __restrict__ out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid, int total_rows = 0) {
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = (rows == 2 && alt_base != nullptr) ? 1u : 0u;
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128>(
        qkv, decay, share, cur_base, out, z_base, z_row_stride, o_norm, out_q8,
        h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, 0u, snaps, first, total_rows);
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap, float* qkv_tmp, float* alpha_tmp,
    float* beta_tmp, const float* dt, const float* a, const SeqBatch& seqs,
    const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
    float norm_eps, void* stream, bool output_sigmoid,
    void* out_q8 = nullptr, bool write_ph128 = false, const std::uint8_t* d_parity = nullptr) {
    const int split_mode = 0;
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
    const bool seqs8_inline_l2 = (split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled();
    if (use_seqs4) {
        return;
    } else if (use_seqs8) {
        if (seqs8_inline_l2) {
            if (d_parity != nullptr) {
                leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<dim3(64, 8), 128, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, n_head, k_heads, norm_eps);
            } else {
                leap_q4_conv_norm_gates_seqs8_nol2_kernel<<<dim3(64, 8), 128, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, n_head, k_heads, norm_eps);
            }
        } else {
            if (d_parity != nullptr) {
                leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<dim3(64, 8), 128, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, n_head, k_heads, norm_eps);
            } else {
                leap_q4_conv_norm_gates_seqs8_kernel<<<dim3(64, 8), 128, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, n_head, k_heads, norm_eps);
            }
        }
        if (seqs8_inline_l2) {
            if (d_parity != nullptr) {
                if (write_ph128) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                if (write_ph128) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            }
        } else {
            if (d_parity != nullptr) {
                if (write_ph128) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                if (write_ph128) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(32, 8), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            }
        }
    }
}
'''


def replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutant target not found: {old[:80]!r}")
    return src.replace(old, new, 1)


def replace_after(src: str, marker: str, old: str, new: str) -> str:
    idx = src.find(marker)
    if idx < 0:
        raise AssertionError(f"mutant marker not found: {marker}")
    head, tail = src[:idx], src[idx:]
    if old not in tail:
        raise AssertionError(f"mutant target not found after {marker}: {old[:80]!r}")
    return head + tail.replace(old, new, 1)


def build_mutants() -> List[Tuple[str, str, str]]:
    m: List[Tuple[str, str, str]] = []
    m.append(("M01_ENV_NO_ABORT",
              replace_once(FIXTURE, "std::abort();", "return false;"),
              "R1_ENV_FAIL_CLOSED_MISSING"))
    m.append(("M02_ENV_DEFAULT_ON",
              replace_once(FIXTURE,
                           "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;",
                           "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return true;"),
              "R1_ENV_DEFAULT_MISSING"))
    m.append(("M03_DROP_SKIP_TEMPLATE",
              replace_once(FIXTURE, "template <bool InitSkinny, bool SKIP_L2_NORM = false>",
                           "template <bool InitSkinny>"),
              "R1_BODY_SKIP_TEMPLATE_MISSING"))
    m.append(("M04_DROP_SKIP_BRANCH",
              FIXTURE.replace("if constexpr (SKIP_L2_NORM)", "if constexpr (false)"),
              "R1_BODY_SKIP_BRANCH_MISSING"))
    m.append(("M05_SKIP_STILL_NORMALIZES",
              replace_once(FIXTURE,
                           "            if constexpr (SKIP_L2_NORM) {\n                qkv_tmp[row * conv_dim + c] = act;",
                           "            if constexpr (SKIP_L2_NORM) {\n                const float sq = block_sum_128(act * act, part);\n                qkv_tmp[row * conv_dim + c] = act;"),
              "R1_BODY_SKIP_STILL_NORMALIZES"))
    m.append(("M06_LEGACY_SEQS8_CHANGED",
              replace_once(FIXTURE, "leap_q4_conv_norm_gates_seq_body<false>(",
                           "leap_q4_conv_norm_gates_seq_body<false, true>("),
              "R1_LEGACY_SEQS8_CONV_CHANGED"))
    m.append(("M07_DPARITY_NOL2_GUARD_REMOVED",
              replace_after(FIXTURE, "leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel",
                            "float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;",
                            "float* snap_past = alt_past;"),
              "R1_DPARITY_NOL2_GUARD_MISSING"))
    m.append(("M08_DPARITY_NOL2_NO_FLIP",
              replace_after(FIXTURE, "leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel",
                            "const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);",
                            "const bool flip = false;"),
              "R1_DPARITY_NOL2_FLIP_MISSING"))
    m.append(("M09_MISSING_NOL2_DPARITY_KERNEL",
              FIXTURE.replace("leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel",
                              "leap_q4_conv_norm_gates_seqs8_dparity_disabled_kernel"),
              "R1_NOL2_KERNELS_MISSING"))
    m.append(("M10_NOL2_WRONG_BODY_TEMPLATE",
              replace_after(FIXTURE, "leap_q4_conv_norm_gates_seqs8_nol2_kernel",
                            "leap_q4_conv_norm_gates_seq_body<false, true>(",
                            "leap_q4_conv_norm_gates_seq_body<false>("),
              "R1_NOL2_WRONG_TEMPLATE"))
    m.append(("M11_HEAD_TEMPLATE_DROP_INLINE",
              replace_once(FIXTURE,
                           "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false>",
                           "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false>"),
              "R1_SEQS8_HEAD_TEMPLATE_MISSING"))
    m.append(("M12_HEAD_HARDCODE_FALSE",
              replace_once(FIXTURE,
                           "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128>",
                           "leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>"),
              "R1_SEQS8_BODY_HARDCODED_FALSE"))
    m.append(("M13_DISPATCH_NO_SPLIT_GATE",
              replace_once(FIXTURE, "(split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled()",
                           "musa_gdn_seqs8_inline_l2_enabled()"),
              "R1_DISPATCH_GATE_MISSING"))
    m.append(("M14_DISPATCH_DROP_STATE_COMBO",
              replace_once(FIXTURE,
                           "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, true>",
                           "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true>"),
              "R1_DISPATCH_STATE_TEMPLATE_MISSING"))
    m.append(("M15_DISPATCH_MISSING_NOL2_CONV",
              replace_after(FIXTURE, "leap_q4_gdn_raw_fp16_step_seqs_fused",
                            "leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<",
                            "leap_q4_conv_norm_gates_seqs8_dparity_nol2_disabled<<<"),
              "R1_DISPATCH_NOL2_CONV_MISSING"))
    m.append(("M16_DISPATCH_DROP_OLD_PATH",
              replace_once(FIXTURE,
                           "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true>",
                           "leap_q4_gdn_fp16_head32_512_seqs8_disabled_kernel<false, true>"),
              "R1_DISPATCH_OLD_PATH_MISSING"))
    m.append(("M17_DISPATCH_GATE_UNUSED",
              FIXTURE.replace("if (seqs8_inline_l2) {", "if (true) {"),
              "R1_DISPATCH_GATE_UNUSED"))
    return m


# =============================================================================
# Tests
# =============================================================================

class TestWaveX21aGdnSeqs8InlineL2(unittest.TestCase):
    def _live(self) -> str:
        self.assertTrue(GDN_HIP.exists(), f"missing {GDN_HIP}")
        return GDN_HIP.read_text(encoding="utf-8")

    def test_r1_static_contract(self) -> None:
        errs = audit_r1(self._live())
        if errs:
            self.fail("R1_GATED_INLINE_L2_STATIC failed:\n" +
                      "\n".join(f"  [{r}] {m}" for r, m in errs[:40]))

    def test_r2_fail_closed_cct(self) -> None:
        src = self._live()
        env_def = extract_env_definition(src)
        self.assertIsNotNone(env_def, "musa_gdn_seqs8_inline_l2_enabled definition not found")
        cct_src = (
            "#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n"
            + env_def
            + "\nint main() { std::printf(\"%d\\n\", musa_gdn_seqs8_inline_l2_enabled() ? 1 : 0); return 0; }\n"
        )
        exe, out, err, td = compile_binary(cct_src, "x21a_env")
        try:
            self.assertIsNotNone(exe, f"CCT compile failed:\n{out}\n{err}")
            valid_cases = [(None, "0"), ("", "0"), ("0", "0"), ("1", "1")]
            for val, want in valid_cases:
                env = os.environ.copy()
                env.pop("HERD_MUSA_GDN_SEQS8_INLINE_L2", None)
                if val is not None:
                    env["HERD_MUSA_GDN_SEQS8_INLINE_L2"] = val
                r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(r.returncode, 0, f"valid env {val!r} aborted: {r.stderr[:300]}")
                self.assertEqual(r.stdout.strip(), want, f"env {val!r}: expected {want}, got {r.stdout!r}")
            for val in ("2", "-1", "true", "01", "1 ", "abc"):
                env = os.environ.copy()
                env["HERD_MUSA_GDN_SEQS8_INLINE_L2"] = val
                r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(r.returncode, 0, f"illegal env {val!r} did not fail-closed")
                self.assertTrue((r.stderr or "").strip(), f"illegal env {val!r} produced no diagnostic")
        finally:
            td.cleanup()

    def test_r3_cpp20_8slot_mixed_rows_3state_dparity_oracle(self) -> None:
        rc, out, err = compile_and_run_cpp(ORACLE_CPP, "x21a_oracle")
        self.assertIsNotNone(rc, f"oracle compile failed:\n{out}\n{err[:2000]}")
        self.assertEqual(rc, 0, f"oracle failed rc={rc}\nstdout={out}\nstderr={err[:2000]}")
        self.assertIn("X21A_ORACLE_OK", out)
        self.assertIn("rows1=", out)
        self.assertIn("rows2=", out)
        self.assertIn("parity0=", out)
        self.assertIn("parity1=", out)

    def test_r4_adversarial_17_single_fault_mutants(self) -> None:
        base = audit_r1(FIXTURE)
        self.assertEqual(base, [], "clean fixture must pass audit_r1: " + str(base))
        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 12)
        for name, src, expected in mutants:
            errs = audit_r1(src)
            ids = [r for r, _m in errs]
            self.assertIn(expected, ids, f"Mutant {name} was NOT killed by {expected}; got {sorted(set(ids))}")


if __name__ == "__main__":
    unittest.main()
