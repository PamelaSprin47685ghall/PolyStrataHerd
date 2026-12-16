#!/usr/bin/env python3
"""Wave X35-B independent adversarial TDD QA suite (pure CPU, no source edits, no GPU).

Ordered contract requirements (N = 4):
  R1  Static + safety contract audit across musa_sym_pp.hpp / musa_sym_pp.hip / seams.cpp:
      (1) Dual-view (__MUSA_BUILD__ and fallback) header declarations/inlines for:
          sym_pp_drw2b_combo_begin, sym_pp_drw2b_combo_stage16, sym_pp_drw2b_d2h_async,
          sym_pp_drw2b_d2h_wait, with fallback bodies inert (nullptr / false / true);
      (2) SymPpRuntime gains 8 fields: d/h/ev_drw2b_combo + armed + unusable,
          ev_drw2b_d2h_ready/done + armed; sym_cleanup_all frees/destroys them;
      (3) sym_pp_drw2b_combo_stage16 validates count in [1,16], rejects stream capture and
          unusable slots, null-fills hptrs[count..15], issues ONE 131456-byte H2D,
          poisons slot on cudaEventRecord failure, and outputs 16B-aligned emb/at/hptrs;
      (4) sym_pp_drw2b_d2h_async rejects capture, orders record(ready, st1) ->
          wait(dma_st[1], ready) -> memcpy(D2H, dma_st[1]) -> record(done, dma_st[1]),
          all on rt.dma_st[1], arms slot; sym_pp_drw2b_d2h_wait is idempotent
          (unarmed -> true, armed -> sync(done) + disarm);
      (5) seams.cpp: fail-closed HERD_MUSA_DRW2B_COMBO_H2D and HERD_MUSA_DRW2B_D2H_STREAM
          (default ON, invalid -> stderr + abort); combo path uses RAII Drw2bComboPtrGuard
          restoring e->cur_/e->at_; 3-H2D fallback retained; D2H stream strictly gated on
          !allow_graph && dev_idx == 1 && !drw2b_prof.active; every wait_draft("wait DRW2B...")
          that precedes a ded_h_picks read calls sym_pp_drw2b_d2h_wait; HERD_MUSA_PACKED_HOST_PROF
          activates only when == "1" and keeps stage0 H2D/broadcast anchors intact.
  R2  2x10-point fail-closed CCT subprocess for HERD_MUSA_DRW2B_COMBO_H2D / D2H_STREAM.
  R3  C++20 UBSan runtime oracle: live extracted SymPpRuntime + combo/d2h functions
      (layout, single H2D, null-fill, ping-pong sync, capture/poison fail-closed,
      exact 4-op D2H sequence, wait idempotency); live Drw2bComboPtrGuard behavioral
      normal/exception unwind restoration; live gate boolean expression oracle.
  R4  >= 16 single-fault mutants over live sources; each killed by its exact rule id.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HPP = ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hpp"
HIP = ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
SEAMS = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x35b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COMBO_ENV_FN = "musa_drw2b_combo_h2d_enabled"
D2H_ENV_FN = "musa_drw2b_d2h_stream_enabled"
COMBO_ENV_VAR = "HERD_MUSA_DRW2B_COMBO_H2D"
D2H_ENV_VAR = "HERD_MUSA_DRW2B_D2H_STREAM"
DRW2B_FN = "sym_pp_draft_rows_and_batch_fused_argmax"
STAGE0_FN = "sym_pp_packed_mtp_stage0"


# ---------------------------------------------------------------------------
# Source parsing helpers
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


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1:]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?(?:override\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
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
            prev_ln = src[prev_nl + 1:prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1, src[start:rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


def extract_struct_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", src)
    if not m:
        return None
    lb = src.find("{", m.start())
    rb = match_delim(src, lb, "{", "}")
    if rb < 0:
        return None
    end = rb + 1
    if end < len(src) and src[end] == ";":
        end += 1
    return m.start(), end, src[m.start():end]


def split_top_level(text: str, sep: str = ",") -> List[str]:
    out: List[str] = []
    depth_p = depth_b = depth_k = depth_angle = 0
    cur: List[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = text[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(text[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
        elif c == "[":
            depth_b += 1
        elif c == "]":
            depth_b -= 1
        elif c == "{":
            depth_k += 1
        elif c == "}":
            depth_k -= 1
        elif c == "<":
            depth_angle += 1
        elif c == ">":
            if depth_angle > 0:
                depth_angle -= 1
        if c == sep and depth_p == 0 and depth_b == 0 and depth_k == 0 and depth_angle == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail or out:
        out.append(tail)
    return out


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_calls(src: str, name: str) -> List[str]:
    res: List[str] = []
    for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        res.append(src[lp + 1:rp])
    return res


def enclosing_clause(text: str, pos: int, back_limit: int = 500, fwd_limit: int = 500) -> str:
    a = pos
    lo = max(0, pos - back_limit)
    while a > lo and text[a - 1] not in ";{}":
        a -= 1
    b = pos
    hi = min(len(text), pos + fwd_limit)
    while b < hi and text[b] not in ";{":
        b += 1
    return text[a:b]


def _fn_params_and_prefix(view: str, name: str) -> Tuple[Optional[str], Optional[str]]:
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", view)
    if not m:
        return None, None
    lp = m.end() - 1
    rp = match_delim(view, lp, "(", ")")
    if rp < 0:
        return None, None
    ls = view.rfind("\n", 0, m.start()) + 1
    prefix = view[ls:m.start()].strip()
    # Multi-line declarations: return type may sit on preceding line if prefix is empty
    if not prefix and ls > 0:
        prev_ls = view.rfind("\n", 0, ls - 1) + 1
        prev = view[prev_ls:ls - 1].strip()
        if prev and not prev.endswith(";") and not prev.endswith("{") and not prev.endswith("}"):
            prefix = prev + " " + prefix
    return view[lp + 1:rp], prefix


# ---------------------------------------------------------------------------
# Numeric constexpr evaluation (for 131456-byte H2D size verification)
# ---------------------------------------------------------------------------

_INT_SUFFIX_RE = re.compile(r"(?<![\w.])(\d+)[uUlL]+\b")
_CAST_RE = re.compile(
    r"\(\s*(?:size_t|std::size_t|uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int32_t|int64_t|"
    r"int|unsigned|unsigned\s+int|unsigned\s+long|unsigned\s+long\s+long|long|long\s+long|float)\s*\)"
)


def eval_const_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    s = expr.strip()
    s = re.sub(r"static_cast\s*<\s*[^>]+>\s*\(([^()]*)\)", r"(\1)", s)
    s = s.replace("sizeof(float)", "4").replace("sizeof(double)", "8")
    s = s.replace("sizeof(uint32_t)", "4").replace("sizeof(int32_t)", "4")
    s = s.replace("sizeof(int64_t)", "8").replace("sizeof(uint64_t)", "8")
    s = _CAST_RE.sub("", s)
    s = _INT_SUFFIX_RE.sub(r"\1", s)

    def repl(m: re.Match[str]) -> str:
        name = m.group(0)
        if name in env:
            return str(env[name])
        return name

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl, s)
    try:
        val = eval(s, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)) and float(val).is_integer():
        return int(val)
    return None


def resolve_constexpr_consts(src: str) -> Dict[str, int]:
    env: Dict[str, int] = {}
    for m in re.finditer(
        r"(?m)^\s*(?:static\s+)?constexpr\s+([A-Za-z_][\w\s:<>]*?)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        src,
    ):
        val = eval_const_expr(m.group(3), env)
        if val is not None:
            env[m.group(2)] = val
    return env


# ---------------------------------------------------------------------------
# R1 Static + safety contract audit
# ---------------------------------------------------------------------------

def audit_header(hpp_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    musa = strip_comments(preprocess_view(hpp_src, {"__MUSA_BUILD__": 1}))
    fb = strip_comments(preprocess_view(hpp_src, {}))

    apis = [
        ("R1_HPP_COMBO_BEGIN_BAD", "sym_pp_drw2b_combo_begin"),
        ("R1_HPP_COMBO_STAGE16_BAD", "sym_pp_drw2b_combo_stage16"),
        ("R1_HPP_D2H_ASYNC_BAD", "sym_pp_drw2b_d2h_async"),
        ("R1_HPP_D2H_WAIT_BAD", "sym_pp_drw2b_d2h_wait"),
    ]
    for rule, name in apis:
        # MUSA declaration view
        params, prefix = _fn_params_and_prefix(musa, name)
        if params is None or prefix is None:
            errs.append((rule, f"{name} declaration missing in MUSA view"))
        else:
            pc = re.sub(r"\s+", "", params)
            p_norm = norm_ws(params)
            parts = [p for p in split_top_level(params) if p.strip()]
            if name == "sym_pp_drw2b_combo_begin":
                if "float*" not in prefix or len(parts) != 1 or "int" not in pc:
                    errs.append((rule, f"{name} MUSA signature must be float*(int)"))
            elif name == "sym_pp_drw2b_combo_stage16":
                ok = (
                    "bool" in prefix and len(parts) >= 9
                    and "SymMtpHPtrs16" in p_norm
                    and pc.count("constint64_t*") >= 2
                    and "void*" in pc
                    and "float**" in pc
                    and "longlong**" in pc
                    and "constfloat*const**" in pc
                    and "int" in p_norm
                )
                if not ok:
                    errs.append((rule, f"{name} MUSA signature mismatch: {p_norm}"))
            elif name == "sym_pp_drw2b_d2h_async":
                ok = (
                    "bool" in prefix and len(parts) >= 5
                    and "void*" in pc and "constvoid*" in pc
                    and "size_t" in pc
                )
                if not ok:
                    errs.append((rule, f"{name} MUSA signature mismatch: {p_norm}"))
            else:  # d2h_wait
                if "bool" not in prefix or len(parts) != 1 or "int" not in pc:
                    errs.append((rule, f"{name} MUSA signature must be bool(int)"))

        # Fallback inline view
        fb_span = find_function_span(fb, name)
        if fb_span is None:
            errs.append((rule, f"{name} inline fallback missing"))
        else:
            fbody = fb_span[2]
            fparams, fprefix = _fn_params_and_prefix(fb, name)
            if fparams is None or fprefix is None:
                errs.append((rule, f"{name} fallback signature unparsable"))
            else:
                if "bool" not in fprefix and "float*" not in fprefix:
                    errs.append((rule, f"{name} fallback return type must match"))
                # inert fallback behavior
                if name == "sym_pp_drw2b_combo_begin":
                    if "return nullptr" not in fbody:
                        errs.append(("R1_HPP_FALLBACK_BEGIN_INERT",
                                     f"{name} fallback must return nullptr"))
                elif name in ("sym_pp_drw2b_combo_stage16", "sym_pp_drw2b_d2h_async"):
                    if "return false" not in fbody:
                        errs.append((("R1_HPP_FALLBACK_STAGE_INERT"
                                      if name == "sym_pp_drw2b_combo_stage16"
                                      else "R1_HPP_FALLBACK_D2H_ASYNC_INERT"),
                                     f"{name} fallback must return false"))
                else:
                    if "return true" not in fbody:
                        errs.append(("R1_HPP_FALLBACK_D2H_WAIT_INERT",
                                     f"{name} fallback must return true"))
    return errs


def audit_hip(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    view = strip_comments(preprocess_view(hip_src, {"__MUSA_BUILD__": 1}))

    # 1. SymPpRuntime fields
    ssp = extract_struct_span(view, "SymPpRuntime")
    if ssp is None:
        errs.append(("R1_HIP_RT_FIELDS_MISSING", "SymPpRuntime struct missing"))
    else:
        sbody = ssp[2]
        for field in (
            "d_drw2b_combo", "h_drw2b_combo", "ev_drw2b_combo",
            "ev_drw2b_combo_armed", "drw2b_combo_unusable",
            "ev_drw2b_d2h_ready", "ev_drw2b_d2h_done", "ev_drw2b_d2h_armed",
        ):
            if not re.search(rf"\b{field}\b", sbody):
                errs.append(("R1_HIP_RT_FIELDS_MISSING", f"SymPpRuntime missing {field}"))

    # 2. Teardown cleanup
    cl = extract_function(view, "sym_cleanup_all")
    if cl is None:
        errs.append(("R1_HIP_CLEANUP_MISSING", "sym_cleanup_all missing"))
    else:
        cleanup_checks = [
            ("d_drw2b_combo", r"cudaFree\s*\([^;]*d_drw2b_combo"),
            ("h_drw2b_combo", r"cudaFreeHost\s*\([^;]*h_drw2b_combo"),
            ("ev_drw2b_combo", r"(?:cudaEventDestroy\s*\([^;]*ev_drw2b_combo|ev_drw2b_combo\s*\[[^\]]*\]\s*=\s*nullptr)"),
            ("ev_drw2b_d2h_ready", r"(?:cudaEventDestroy\s*\([^;]*ev_drw2b_d2h_ready|ev_drw2b_d2h_ready\s*\[[^\]]*\]\s*=\s*nullptr)"),
            ("ev_drw2b_d2h_done", r"(?:cudaEventDestroy\s*\([^;]*ev_drw2b_d2h_done|ev_drw2b_d2h_done\s*\[[^\]]*\]\s*=\s*nullptr)"),
        ]
        for cname, pat in cleanup_checks:
            if not re.search(pat, cl):
                errs.append(("R1_HIP_CLEANUP_MISSING", f"sym_cleanup_all missing cleanup for {cname}"))

    # 3. combo_begin
    bfn = extract_function(view, "sym_pp_drw2b_combo_begin")
    if bfn is None:
        errs.append(("R1_COMBO_BEGIN_FN_MISSING", "sym_pp_drw2b_combo_begin missing in MUSA view"))
    else:
        if not (
            "ev_drw2b_combo_armed" in bfn
            and "cudaEventSynchronize" in bfn
            and ("h_drw2b_combo" in bfn or "combo_ensure" in bfn)
            and re.search(r"return\s+[^;]*h_drw2b_combo", bfn)
        ):
            errs.append(("R1_COMBO_BEGIN_FN_BAD",
                         "combo_begin must wait armed event, lazily init and return host combo buffer"))

    # 4. combo_stage16
    sfn = extract_function(view, "sym_pp_drw2b_combo_stage16")
    if sfn is None:
        errs.append(("R1_STAGE16_FN_MISSING", "sym_pp_drw2b_combo_stage16 missing in MUSA view"))
    else:
        ws = norm_ws(sfn)
        has_lo = re.search(r"\bcount\s*<\s*1\b", ws) or re.search(r"\bcount\s*<=\s*0\b", ws)
        has_hi = re.search(r"\bcount\s*>\s*16\b", ws)
        if not (has_lo and has_hi):
            errs.append(("R1_STAGE16_BOUNDS_MISSING", "stage16 must reject count < 1 or count > 16"))
        if "cudaStreamIsCapturing" not in sfn or "cudaStreamCaptureStatusNone" not in sfn:
            errs.append(("R1_STAGE16_CAPTURE_MISSING", "stage16 must reject stream capture"))
        if not re.search(
            r"if\s*\([^;{}]*drw2b_combo_unusable[^;{}]*\)\s*(?:\{\s*)?return\s+false\s*;", ws
        ):
            errs.append(("R1_STAGE16_UNUSABLE_MISSING",
                         "stage16 must reject unusable (poisoned) slot"))
        nullfill = (
            re.search(r"for\s*\([^)]*k\s*=\s*count[^)]*<\s*16[^)]*\)\s*[^;{}]*hp\s*\[[^\]]*\]\s*=\s*nullptr", sfn)
            or re.search(r"for\s*\([^;]*;[^;]*<\s*16[^;]*;[^)]*\)\s*(?:\{[^}]*nullptr|[^;{}]*nullptr)", sfn)
            or re.search(r"std::fill\s*\([^;]*nullptr", sfn)
        )
        if not nullfill:
            errs.append(("R1_STAGE16_NULLFILL_MISSING",
                         "stage16 must null-fill hptrs[count..15]"))
        if sfn.count("cudaMemcpyHostToDevice") != 1 or "cudaMemcpyDeviceToHost" in sfn:
            errs.append(("R1_STAGE16_H2D_COUNT_BAD",
                         "stage16 must issue exactly one HostToDevice cudaMemcpyAsync"))
        consts = resolve_constexpr_consts(view)
        mcalls = find_calls(sfn, "cudaMemcpyAsync")
        size_ok = False
        if len(mcalls) >= 1:
            margs = split_top_level(mcalls[0])
            if len(margs) >= 3 and eval_const_expr(margs[2], consts) == 131456:
                size_ok = True
        if not size_ok:
            errs.append(("R1_STAGE16_H2D_SIZE_BAD",
                         "stage16 single H2D byte count must evaluate to 131456"))
        if not re.search(
            r"cudaEventRecord[\s\S]{0,400}?drw2b_combo_unusable\s*\[[^\]]*\]\s*=\s*true", sfn
        ):
            errs.append(("R1_STAGE16_POISON_MISSING",
                         "stage16 must poison slot when cudaEventRecord fails"))

    # 5. d2h_async
    dfn = extract_function(view, "sym_pp_drw2b_d2h_async")
    if dfn is None:
        errs.append(("R1_D2H_ASYNC_FN_MISSING", "sym_pp_drw2b_d2h_async missing in MUSA view"))
    else:
        if "cudaStreamIsCapturing" not in dfn or "cudaStreamCaptureStatusNone" not in dfn:
            errs.append(("R1_D2H_CAPTURE_MISSING", "d2h_async must reject stream capture"))
        dcalls = find_calls(dfn, "cudaMemcpyAsync")
        if (not dcalls or "cudaMemcpyDeviceToHost" not in dcalls[0]
                or "cudaMemcpyHostToDevice" in dfn):
            errs.append(("R1_D2H_MEMCPY_DIR_BAD",
                         "d2h_async must issue DeviceToHost cudaMemcpyAsync only"))
        m_ready = re.search(
            r"cudaEventRecord\s*\(\s*[^,]*ev_drw2b_d2h_ready\s*\[[^\]]*\]\s*,\s*([^)]+)\)", dfn
        )
        if not m_ready:
            errs.append(("R1_D2H_READY_RECORD_MISSING",
                         "d2h_async must record ev_drw2b_d2h_ready on st1"))
        wcalls = find_calls(dfn, "cudaStreamWaitEvent")
        if not wcalls:
            errs.append(("R1_D2H_WAIT_EVENT_MISSING",
                         "d2h_async must cudaStreamWaitEvent on dma_st[1]"))
        m_done = re.search(
            r"cudaEventRecord\s*\(\s*[^,]*ev_drw2b_d2h_done\s*\[[^\]]*\]\s*,\s*([^)]+)\)", dfn
        )
        if not m_done:
            errs.append(("R1_D2H_DONE_RECORD_MISSING",
                         "d2h_async must record ev_drw2b_d2h_done on dma_st[1]"))

        dma_aliases = {"rt.dma_st[1]"}
        for am in re.finditer(
            r"(?m)^\s*(?:const\s+)?cudaStream_t\s+(\w+)\s*=\s*([^;]*dma_st\s*\[\s*1\s*\][^;]*);", dfn
        ):
            dma_aliases.add(am.group(1))

        def is_dma1(arg: str) -> bool:
            sc = re.sub(r"\s+", "", arg)
            if "dma_st[1]" in sc:
                return True
            for a in dma_aliases:
                if a == "rt.dma_st[1]":
                    continue
                if re.search(rf"\b{re.escape(a)}\b", arg):
                    return True
            return False

        stream_bad = False
        if dcalls:
            dargs = split_top_level(dcalls[0])
            if len(dargs) >= 5 and not is_dma1(dargs[4]):
                stream_bad = True
        if wcalls:
            wargs = split_top_level(wcalls[0])
            if wargs and not is_dma1(wargs[0]):
                stream_bad = True
        if m_done and not is_dma1(m_done.group(1)):
            stream_bad = True
        if stream_bad:
            errs.append(("R1_D2H_STREAM_WRONG",
                         "d2h wait/memcpy/done-record must run on rt.dma_st[1]"))

        if m_ready and wcalls and dcalls and m_done:
            p_ready = m_ready.start()
            p_wait = re.search(r"cudaStreamWaitEvent\s*\(", dfn).start()
            p_copy = re.search(r"cudaMemcpyAsync\s*\(", dfn).start()
            p_done = m_done.start()
            if not (p_ready < p_wait < p_copy < p_done):
                errs.append(("R1_D2H_ORDER_BAD",
                             "d2h order must be record(ready) -> wait -> memcpy -> record(done)"))

        if not re.search(r"ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*true\s*;", dfn):
            errs.append(("R1_D2H_ARM_MISSING", "d2h_async must arm the slot"))

    # 6. d2h_wait
    wfn = extract_function(view, "sym_pp_drw2b_d2h_wait")
    if wfn is None:
        errs.append(("R1_D2H_WAIT_FN_BAD", "sym_pp_drw2b_d2h_wait missing in MUSA view"))
    else:
        ok = (
            "ev_drw2b_d2h_armed" in wfn
            and "cudaEventSynchronize" in wfn
            and re.search(r"ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*false\s*;", wfn) is not None
            and re.search(r"return\s+true\s*;", wfn) is not None
        )
        if not ok:
            errs.append(("R1_D2H_WAIT_FN_BAD",
                         "d2h_wait must check armed, sync done event, disarm, and return true when unarmed"))
    return errs


def audit_env_fn(src: str, fn_name: str, var_name: str, prefix: str,
                 default_on: bool = True) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(src, fn_name)
    if fn is None:
        return [(f"{prefix}_FN_MISSING", f"missing {fn_name}")]
    c = strip_comments(fn)
    ws = norm_ws(c)
    if not re.search(rf"\bgetenv\s*\(\s*\"{re.escape(var_name)}\"", c):
        errs.append((f"{prefix}_VAR_MISSING", f"{fn_name} must call getenv(\"{var_name}\")"))
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", c):
        errs.append((f"{prefix}_ABORT_MISSING", f"{fn_name} missing fail-closed abort()"))
    has_stderr = (
        re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(var_name)}", c, re.S) is not None
        or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(var_name)}[^;]*stderr", c, re.S) is not None
    )
    if not has_stderr:
        errs.append((f"{prefix}_STDERR_MISSING", f"{fn_name} missing stderr diagnostic with {var_name}"))
    exp_def = "true" if default_on else "false"
    if not re.search(rf"if\s*\([^;{{}}]*!\s*v\b[^;{{}}]*\)\s*(?:\{{\s*)?return\s+{exp_def}\s*;", ws):
        errs.append((f"{prefix}_DEFAULT_BAD", f"{fn_name} must default {exp_def} for unset/empty {var_name}"))
    if not re.search(r"['\"]1['\"][^;]*return\s+true\s*;", ws):
        errs.append((f"{prefix}_ONE_MISSING", f"{fn_name} must return true for '1'"))
    if not re.search(r"['\"]0['\"][^;]*return\s+false\s*;", ws):
        errs.append((f"{prefix}_ZERO_MISSING", f"{fn_name} must return false for '0'"))
    return errs


def audit_seams(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    view = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))

    errs.extend(audit_env_fn(view, COMBO_ENV_FN, COMBO_ENV_VAR, "R1_ENV_COMBO", default_on=False))
    errs.extend(audit_env_fn(view, D2H_ENV_FN, D2H_ENV_VAR, "R1_ENV_D2H", default_on=False))

    fn = extract_function(view, DRW2B_FN)
    if fn is None:
        errs.append(("R1_SEAMS_DRW2B_FN_MISSING", f"{DRW2B_FN} missing"))
    else:
        for tok in (COMBO_ENV_FN, "sym_pp_drw2b_combo_begin", "sym_pp_drw2b_combo_stage16"):
            if tok not in fn:
                errs.append(("R1_SEAMS_COMBO_PATH_MISSING", f"{DRW2B_FN} missing {tok}"))
        gsp = extract_struct_span(fn, "Drw2bComboPtrGuard")
        if gsp is None:
            errs.append(("R1_SEAMS_RAII_GUARD_MISSING", "Drw2bComboPtrGuard struct missing"))
        else:
            gbody = gsp[2]
            if (
                "~Drw2bComboPtrGuard" not in gbody
                or not re.search(r"->cur_\s*=\s*\w+", gbody)
                or not re.search(r"->at_\s*=\s*\w+", gbody)
            ):
                errs.append(("R1_SEAMS_RAII_GUARD_MISSING",
                             "Drw2bComboPtrGuard destructor must restore cur_ and at_"))

        if "sym_pp_stage_drw2b_hptrs(" not in fn or "sym_pp_stage_drw2b_hptrs16(" not in fn:
            errs.append(("R1_SEAMS_FALLBACK_H2D_REMOVED",
                         "3-H2D fallback sym_pp_stage_drw2b_hptrs/16 calls removed"))

        m_gate = re.search(r"\bmusa_drw2b_d2h_stream_enabled\s*\(", fn)
        if m_gate is None:
            errs.append(("R1_SEAMS_D2H_GATE_MISSING",
                         f"{DRW2B_FN} must gate D2H stream with {D2H_ENV_FN}()"))
        else:
            clause = enclosing_clause(fn, m_gate.start(), 500, 500)
            sn = norm_ws(clause)
            gate_ok = (
                re.search(r"!\s*allow_graph\b", sn) is not None
                and re.search(r"\b(?:dev_idx|e->device_|device_)\s*==\s*1\b", sn) is not None
                and re.search(r"!\s*drw2b_prof\s*\.\s*active\b", sn) is not None
            )
            if not gate_ok:
                errs.append(("R1_SEAMS_D2H_GATE_MISSING",
                             "D2H stream must require !allow_graph && dev_idx == 1 && !drw2b_prof.active"))
            if "sym_pp_drw2b_d2h_async" not in fn:
                errs.append(("R1_SEAMS_D2H_GATE_MISSING",
                             f"{DRW2B_FN} missing sym_pp_drw2b_d2h_async call"))

    # Call-site wait discipline across seams.cpp
    if len(re.findall(r"\bsym_pp_drw2b_d2h_wait\s*\(", view)) < 3:
        errs.append(("R1_SEAMS_D2H_WAIT_CALLS_MISSING",
                     "fewer than 3 sym_pp_drw2b_d2h_wait call sites"))
    for m in re.finditer(r"wait_draft\s*\(\s*\"wait DRW2B", view):
        nxt = view.find("ded_h_picks[", m.end())
        if nxt < 0 or nxt - m.end() > 3500:
            continue
        seg = view[m.end():nxt]
        if not re.search(r"\bsym_pp_drw2b_d2h_wait\s*\(", seg):
            errs.append(("R1_SEAMS_D2H_WAIT_AFTER_DRAFT_MISSING",
                         f"wait_draft(DRW2B...) at offset {m.start()} followed by ded_h_picks read without sym_pp_drw2b_d2h_wait"))

    # Stage0 HERD_MUSA_PACKED_HOST_PROF audit
    s0 = extract_function(view, STAGE0_FN)
    if s0 is None:
        errs.append(("R1_SEAMS_HOST_PROF_BAD", f"{STAGE0_FN} missing"))
    else:
        m_prof = re.search(r"\"HERD_MUSA_PACKED_HOST_PROF\"", s0)
        if m_prof is None:
            errs.append(("R1_SEAMS_HOST_PROF_BAD", "missing HERD_MUSA_PACKED_HOST_PROF"))
        else:
            win = s0[max(0, m_prof.start() - 200):m_prof.start() + 450]
            wsn = norm_ws(win)
            exact_one = re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'", wsn) or \
                        re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*!\s*v\s*\[\s*1\s*\]", wsn)
            if not exact_one:
                errs.append(("R1_SEAMS_HOST_PROF_BAD",
                             "HERD_MUSA_PACKED_HOST_PROF must activate only on exact \"1\""))
        anchor1 = re.search(
            r"cudaMemcpyAsync\s*\(\s*e0->cur_\s*,\s*h_r\s*,\s*cur_bytes\s*,\s*cudaMemcpyHostToDevice\s*,\s*st0\s*\)",
            s0,
        )
        anchor2 = re.search(
            r"sym_pp_broadcast_hc_rows\s*\(\s*e0->cur_\s*,\s*e0->r_\s*,\s*tot_rows\s*,\s*e0->streams\s*\(\s*\)\s*,\s*int\s*\(\s*e_row\s*\)\s*,\s*e0->st_\s*\)",
            s0,
        )
        if not (anchor1 and anchor2):
            errs.append(("R1_SEAMS_HOST_PROF_BAD",
                         "stage0 H2D/broadcast anchors altered"))
    return errs


def audit_all(hpp_src: str, hip_src: str, seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    errs.extend(audit_header(hpp_src))
    errs.extend(audit_hip(hip_src))
    errs.extend(audit_seams(seams_src))
    return errs


# ---------------------------------------------------------------------------
# Compile cache helper
# ---------------------------------------------------------------------------

def compile_cached_cpp(code: str, tag: str,
                       extra_flags: Sequence[str] = ()) -> Tuple[Optional[pathlib.Path], str]:
    h = hashlib.sha256((tag + "\0" + " ".join(extra_flags) + "\0" + code).encode()).hexdigest()[:24]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}.exe"
    if exe.exists():
        return exe, ""
    cpp.write_text(code)
    cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None, f"g++ failed ({r.returncode}):\n{r.stderr[-3000:]}"
    return exe, ""


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT
# ---------------------------------------------------------------------------

def run_env_cct(seams_src: str, fn_name: str, var_name: str, default_on: bool = True) -> Tuple[bool, str]:
    view = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    fn = extract_function(view, fn_name)
    if fn is None:
        return False, f"live source missing {fn_name}"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
        + fn + "\n"
        + "int main() { std::printf(\"%d\\n\", " + fn_name + "() ? 1 : 0); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, f"x35b_env_{fn_name}", ["-O0"])
    if exe is None:
        return False, err
    def_out = "1\n" if default_on else "0\n"
    cases = [
        (None, 0, def_out, False),
        ("", 0, def_out, False),
        ("1", 0, "1\n", False),
        ("0", 0, "0\n", False),
        ("2", -1, "", True),
        ("true", -1, "", True),
        (" 1", -1, "", True),
        ("10", -1, "", True),
        ("-1", -1, "", True),
        ("yes", -1, "", True),
    ]
    msgs: List[str] = []
    ok = True
    for val, exp_rc, exp_out, exp_abort in cases:
        env = {k: v for k, v in os.environ.items() if k not in (COMBO_ENV_VAR, D2H_ENV_VAR)}
        if val is not None:
            env[var_name] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        if exp_abort:
            if r.returncode == 0 or var_name not in r.stderr:
                ok = False
                msgs.append(f"env={val!r}: expected abort+stderr({var_name}), rc={r.returncode} stderr={r.stderr!r}")
        else:
            if r.returncode != exp_rc or r.stdout != exp_out:
                ok = False
                msgs.append(f"env={val!r}: expected rc={exp_rc} out={exp_out!r}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
    return ok, "\n".join(msgs) if msgs else "env CCT 10/10 ok"


# ---------------------------------------------------------------------------
# R3 C++20 UBSan runtime oracles
# ---------------------------------------------------------------------------

_UBSAN_FLAGS = ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all"]

_CUDA_MOCK_PRELUDE = r'''
#include <algorithm>
#include <atomic>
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
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1
};

struct MockEvent { int id; };
struct MockStreamTag { int id; };
static MockStreamTag g_st1_tag{1};
static MockStreamTag g_dma0_tag{2};
static MockStreamTag g_dma1_tag{3};
static cudaStream_t g_st1 = &g_st1_tag;
static cudaStream_t g_dma1 = &g_dma1_tag;

struct MockOp { int kind; void* ptr; void* stream; size_t bytes; int memkind; };
// kind: 1=record, 2=wait_event, 3=memcpy, 4=event_sync
static std::vector<MockOp> g_ops;
static bool g_capturing = false;
static bool g_fail_event_record = false;
static bool g_fail_d2h_copy = false;
static bool g_fail_h2d_copy = false;
static int g_h2d_calls = 0, g_d2h_calls = 0, g_sync_calls = 0, g_record_calls = 0, g_wait_calls = 0;
static size_t g_last_h2d_bytes = 0, g_last_d2h_bytes = 0, g_last_malloc_bytes = 0, g_last_host_alloc_bytes = 0;
static size_t g_last_d2h_chunk = 0;
static void* g_last_h2d_dst = nullptr;
static const void* g_last_h2d_src = nullptr;
static cudaStream_t g_last_h2d_stream = nullptr;
static void* g_last_d2h_dst = nullptr;
static const void* g_last_d2h_src = nullptr;
static cudaStream_t g_last_d2h_stream = nullptr;
static cudaEvent_t g_last_record_event = nullptr;
static cudaStream_t g_last_record_stream = nullptr;
static cudaEvent_t g_last_wait_event = nullptr;
static cudaStream_t g_last_wait_stream = nullptr;
static cudaEvent_t g_last_sync_event = nullptr;
static int g_malloc_calls = 0, g_host_alloc_calls = 0, g_event_create_calls = 0;
static int g_cur_dev = 1;
static bool g_is_ready = true;
static MockEvent g_event_pool[256];
static int g_event_pool_n = 0;

template <typename T>
static cudaError_t cudaMalloc(T** p, size_t bytes) {
    ++g_malloc_calls;
    g_last_malloc_bytes = bytes;
    *p = static_cast<T*>(std::calloc(1, bytes));
    return *p ? cudaSuccess : cudaErrorInvalidValue;
}
template <typename T>
static cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned) {
    ++g_host_alloc_calls;
    g_last_host_alloc_bytes = bytes;
    *p = static_cast<T*>(std::calloc(1, bytes));
    return *p ? cudaSuccess : cudaErrorInvalidValue;
}
static cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
static cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
static cudaError_t cudaGetDevice(int* d) { *d = g_cur_dev; return cudaSuccess; }
static cudaError_t cudaSetDevice(int d) { g_cur_dev = d; return cudaSuccess; }
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) {
    if (g_event_pool_n >= 256) return cudaErrorInvalidValue;
    g_event_pool[g_event_pool_n].id = g_event_pool_n + 1;
    *ev = &g_event_pool[g_event_pool_n++];
    ++g_event_create_calls;
    return cudaSuccess;
}
static cudaError_t cudaEventCreate(cudaEvent_t* ev) { return cudaEventCreateWithFlags(ev, 0); }
static cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
static cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    ++g_sync_calls;
    g_last_sync_event = ev;
    g_ops.push_back({4, ev, nullptr, 0, 0});
    return cudaSuccess;
}
static cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st) {
    if (g_fail_event_record) return cudaErrorInvalidValue;
    ++g_record_calls;
    g_last_record_event = ev;
    g_last_record_stream = st;
    g_ops.push_back({1, ev, st, 0, 0});
    return cudaSuccess;
}
static cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned) {
    ++g_wait_calls;
    g_last_wait_event = ev;
    g_last_wait_stream = st;
    g_ops.push_back({2, ev, st, 0, 0});
    return cudaSuccess;
}
static cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
    *st = g_capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t stream) {
    if (kind == cudaMemcpyHostToDevice) {
        if (g_fail_h2d_copy) return cudaErrorInvalidValue;
        std::memcpy(dst, src, bytes);
        ++g_h2d_calls;
        g_last_h2d_dst = dst;
        g_last_h2d_src = src;
        g_last_h2d_bytes = bytes;
        g_last_h2d_stream = stream;
    } else if (kind == cudaMemcpyDeviceToHost) {
        if (g_fail_d2h_copy) return cudaErrorInvalidValue;
        std::memcpy(dst, src, bytes);
        ++g_d2h_calls;
        g_last_d2h_dst = dst;
        g_last_d2h_src = src;
        g_last_d2h_bytes = bytes;
        g_last_d2h_chunk = bytes;
        g_last_d2h_stream = stream;
    } else {
        std::memcpy(dst, src, bytes);
    }
    g_ops.push_back({3, dst, stream, bytes, kind});
    return cudaSuccess;
}
static cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
    return cudaMemcpyAsync(dst, src, bytes, kind, nullptr);
}
static void mock_reset() {
    g_ops.clear();
    g_h2d_calls = g_d2h_calls = g_sync_calls = g_record_calls = g_wait_calls = 0;
    g_last_h2d_bytes = g_last_d2h_bytes = 0;
    g_last_h2d_dst = nullptr;
    g_last_h2d_src = nullptr;
    g_last_h2d_stream = nullptr;
    g_last_d2h_dst = nullptr;
    g_last_d2h_src = nullptr;
    g_last_d2h_stream = nullptr;
    g_last_record_event = nullptr;
    g_last_record_stream = nullptr;
    g_last_wait_event = nullptr;
    g_last_wait_stream = nullptr;
    g_last_sync_event = nullptr;
    g_last_malloc_bytes = g_last_host_alloc_bytes = 0;
    g_malloc_calls = g_host_alloc_calls = g_event_create_calls = 0;
}

struct ImmaU4DenseMeta { int dummy = 0; };
struct U3SplitPartial { int dummy = 0; };
struct SymEp2Context { int dummy = 0; };
struct SymMtpHPtrs16 { const float* p[16]; };
'''


def _find_all_fn_spans(view: str) -> Dict[str, Tuple[int, int, str]]:
    names = set(re.findall(
        r"(?m)^\s*(?:static\s+|inline\s+|extern\s+)*"
        r"(?:bool|void|int|size_t|std::size_t|float\s*\*|long\s+long\s*\*|uint8_t\s*\*|const\s+float\s*\*)\s+"
        r"([A-Za-z_]\w*)\s*\(",
        view,
    ))
    out: Dict[str, Tuple[int, int, str]] = {}
    for nm in names:
        sp = find_function_span(view, nm)
        if sp is not None:
            out[nm] = sp
    return out


def _fn_signature(fn_text: str) -> Optional[str]:
    idx = fn_text.find("{")
    if idx < 0:
        return None
    return fn_text[:idx].rstrip() + ";"


def _build_const_decls(hip_view: str, needed_text: str) -> List[str]:
    defs: List[Tuple[str, str, str, bool]] = []
    for m in re.finditer(
        r"(?m)^\s*(static\s+)?constexpr\s+([A-Za-z_][\w\s:<>]*?)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        hip_view,
    ):
        defs.append((m.group(2).strip(), m.group(3), m.group(4).strip(), m.group(1) is not None))
    env: Dict[str, int] = {}
    for ty, name, expr, _is_static in defs:
        val = eval_const_expr(expr, env)
        if val is not None:
            env[name] = val
    decls: List[str] = []
    for ty, name, _expr, _is_static in defs:
        if name not in env:
            continue
        if not re.search(rf"\b{re.escape(name)}\b", needed_text):
            continue
        tclean = norm_ws(ty)
        if "size_t" in tclean or "unsigned" in tclean or "uint" in tclean:
            decls.append(f"static constexpr {tclean} {name} = {env[name]};")
        elif "int" in tclean:
            decls.append(f"static constexpr {tclean} {name} = {env[name]};")
        else:
            decls.append(f"static constexpr long long {name} = {env[name]};")
    return decls


def build_r3_combo_harness(hip_src: str) -> Tuple[Optional[pathlib.Path], str]:
    view = strip_comments(preprocess_view(hip_src, {"__MUSA_BUILD__": 1}))
    spans = _find_all_fn_spans(view)
    roots = [
        "sym_pp_drw2b_combo_begin",
        "sym_pp_drw2b_combo_stage16",
        "sym_pp_drw2b_d2h_async",
        "sym_pp_drw2b_d2h_wait",
    ]
    missing = [r for r in roots if r not in spans]
    if missing:
        return None, f"live hip missing functions: {missing}"
    ssp = extract_struct_span(view, "SymPpRuntime")
    if ssp is None:
        return None, "SymPpRuntime struct missing"

    exclude = {"sym_rt", "sym_pp_is_ready", "sym_pp_rt"}
    included: Dict[str, str] = {}
    stack = list(roots)
    while stack:
        nm = stack.pop()
        if nm in included or nm in exclude or nm not in spans:
            continue
        text = spans[nm][2]
        included[nm] = text
        for call in re.findall(r"\b([A-Za-z_]\w*)\s*\(", text):
            if call in spans and call not in included and call not in exclude:
                if any(k in call for k in ("drw2b", "combo", "d2h")):
                    stack.append(call)

    needed_text = ssp[2] + "\n" + "\n".join(included.values())
    const_decls = _build_const_decls(view, needed_text)
    fwd_decls = []
    for nm, text in included.items():
        sig = _fn_signature(text)
        if sig:
            fwd_decls.append(sig)
    fn_defs = [included[nm] for nm in included]

    cpp = (
        _CUDA_MOCK_PRELUDE
        + "\n".join(const_decls) + "\n"
        + ssp[2] + "\n"
        + "static SymPpRuntime g_rt;\n"
        + "static SymPpRuntime& sym_rt() noexcept { return g_rt; }\n"
        + "static bool sym_pp_is_ready() noexcept { return g_is_ready; }\n"
        + "\n".join(fwd_decls) + "\n"
        + "\n".join(fn_defs) + "\n"
        + r'''
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAIL: %s (line %d)\n", msg, __LINE__); return 1; } } while (0)

int main() {
    g_rt.dma_st[0] = &g_dma0_tag;
    g_rt.dma_st[1] = &g_dma1_tag;
    g_rt.ready.store(true);

    // ---- 1. combo_begin lazy allocation & layout ----
    mock_reset();
    float* h0 = sym_pp_drw2b_combo_begin(0);
    CHECK(h0 != nullptr, "combo_begin(0) must return non-null host buffer");
    CHECK(g_sync_calls == 0, "first combo_begin(0) must not sync");
    CHECK(g_malloc_calls == 1 && g_host_alloc_calls == 1, "combo_begin must allocate dev+host buffers");
    CHECK(g_last_malloc_bytes == 131456u && g_last_host_alloc_bytes == 131456u, "combo buffers must be 131456 B");
    CHECK((reinterpret_cast<uintptr_t>(h0) & 15u) == 0u, "host combo buffer must be 16B aligned");
    float* hbuf[2] = {h0, nullptr};
    for (int i = 0; i < 16; ++i) hbuf[0][i] = float(i);
    hbuf[0][32767] = -77.25f;

    const float* ptrs[16];
    float pbuf[16];
    for (int i = 0; i < 16; ++i) { pbuf[i] = float(i); ptrs[i] = &pbuf[i]; }
    SymMtpHPtrs16 hp{};
    for (int i = 0; i < 16; ++i) hp.p[i] = ptrs[i];
    int64_t apos[16], aturn[16];
    for (int i = 0; i < 16; ++i) { apos[i] = 700 + i * 3; aturn[i] = -50 - i; }

    struct Row { int count; int slot; };
    const Row rows[] = {{1, 0}, {8, 0}, {12, 1}, {16, 0}};
    for (const Row& r : rows) {
        const int sb = r.slot & 1;
        if (hbuf[sb] == nullptr) {
            mock_reset();
            float* hb = sym_pp_drw2b_combo_begin(r.slot);
            CHECK(hb != nullptr, "combo_begin must allocate slot 1");
            CHECK((reinterpret_cast<uintptr_t>(hb) & 15u) == 0u, "slot 1 host buffer must be 16B aligned");
            hbuf[sb] = hb;
            for (int i = 0; i < 16; ++i) hbuf[sb][i] = 500.0f * sb + float(i);
            hbuf[sb][32767] = -77.25f - float(sb);
        }
        float* cur = nullptr;
        long long* at = nullptr;
        const float* const* hptrs = nullptr;
        const bool was_armed = g_rt.ev_drw2b_combo_armed[sb];
        mock_reset();
        CHECK(sym_pp_drw2b_combo_stage16(r.slot, hp, r.count, apos, aturn, g_st1, &cur, &at, &hptrs),
              "stage16 must succeed");
        CHECK(g_h2d_calls == 1, "stage16 must issue exactly 1 H2D");
        CHECK(g_d2h_calls == 0, "stage16 must issue 0 D2H");
        CHECK(g_last_h2d_bytes == 131456u, "stage16 H2D must copy 131456 bytes");
        CHECK(g_last_h2d_stream == g_st1, "stage16 H2D must use st1");
        CHECK(g_last_h2d_dst == reinterpret_cast<void*>(g_rt.d_drw2b_combo[sb]), "H2D dst must be slot device buffer");
        CHECK(g_last_h2d_src == reinterpret_cast<const void*>(hbuf[sb]), "H2D src must be slot host buffer base");
        CHECK(g_sync_calls == (was_armed ? 1 : 0), "stage16 sync iff slot was armed");
        if (was_armed) CHECK(g_last_sync_event == g_rt.ev_drw2b_combo[sb], "stage16 must sync slot combo event");
        uint8_t* dbase = g_rt.d_drw2b_combo[sb];
        CHECK(cur == reinterpret_cast<float*>(dbase), "out_cur must point to offset 0");
        CHECK(reinterpret_cast<uint8_t*>(at) == dbase + 131072, "out_at must be at +131072");
        CHECK(reinterpret_cast<const uint8_t*>(hptrs) == dbase + 131328, "out_hptrs must be at +131328");
        CHECK((reinterpret_cast<uintptr_t>(at) & 15u) == 0u, "out_at must be 16B aligned");
        CHECK((reinterpret_cast<uintptr_t>(hptrs) & 15u) == 0u, "out_hptrs must be 16B aligned");
        for (int i = 0; i < 16; ++i) CHECK(cur[i] == 500.0f * sb + float(i), "emb prefix mismatch on device");
        CHECK(cur[32767] == -77.25f - float(sb), "emb tail mismatch on device");
        for (int i = 0; i < r.count; ++i) {
            CHECK(at[2 * i] == apos[i], "at pos mismatch");
            CHECK(at[2 * i + 1] == aturn[i], "at turn mismatch");
        }
        for (int i = 0; i < r.count; ++i) CHECK(hptrs[i] == ptrs[i], "hptrs prefix mismatch");
        for (int i = r.count; i < 16; ++i) CHECK(hptrs[i] == nullptr, "hptrs tail must be null-filled");
        CHECK(g_last_record_event == g_rt.ev_drw2b_combo[sb], "stage16 must record slot combo event");
        CHECK(g_last_record_stream == g_st1, "stage16 must record event on st1");
        CHECK(g_rt.ev_drw2b_combo_armed[sb], "stage16 must arm slot");
    }

    // ---- 2. combo_begin armed wait + 2-slot ping-pong ----
    mock_reset();
    float* hb0 = sym_pp_drw2b_combo_begin(0);
    CHECK(hb0 == hbuf[0], "combo_begin(0) must return same host buffer");
    CHECK(g_sync_calls == 1, "combo_begin on armed slot 0 must sync");
    CHECK(g_last_sync_event == g_rt.ev_drw2b_combo[0], "combo_begin must sync slot 0 event");
    CHECK(!g_rt.ev_drw2b_combo_armed[0], "combo_begin must clear armed flag");
    mock_reset();
    float* hb0b = sym_pp_drw2b_combo_begin(0);
    CHECK(hb0b == hbuf[0] && g_sync_calls == 0, "second combo_begin(0) must not sync");
    mock_reset();
    float* h2 = sym_pp_drw2b_combo_begin(2);
    CHECK(h2 == hbuf[0], "slot 2 must alias slot 0");
    CHECK(g_sync_calls == 0, "unarmed slot 2 alias must not sync");
    mock_reset();
    float* h3 = sym_pp_drw2b_combo_begin(3);
    CHECK(h3 == hbuf[1], "slot 3 must alias slot 1");
    CHECK(g_sync_calls == 1 && g_last_sync_event == g_rt.ev_drw2b_combo[1], "slot 3 must sync armed slot 1 event");

    // ---- 3. bounds & null rejection ----
    SymMtpHPtrs16 hpd{};
    float* cur = nullptr; long long* at = nullptr; const float* const* hptrs = nullptr;
    mock_reset();
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 0, apos, aturn, g_st1, &cur, &at, &hptrs), "count 0 rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, -1, apos, aturn, g_st1, &cur, &at, &hptrs), "count -1 rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 17, apos, aturn, g_st1, &cur, &at, &hptrs), "count 17 rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 32, apos, aturn, g_st1, &cur, &at, &hptrs), "count 32 rejected");
    CHECK(g_h2d_calls == 0 && g_record_calls == 0, "bad count must perform 0 H2D/records");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, nullptr, aturn, g_st1, &cur, &at, &hptrs), "null all_pos rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, nullptr, g_st1, &cur, &at, &hptrs), "null all_turn rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, aturn, nullptr, &cur, &at, &hptrs), "null st1 rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, aturn, g_st1, nullptr, &at, &hptrs), "null out_cur rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, aturn, g_st1, &cur, nullptr, &hptrs), "null out_at rejected");
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, aturn, g_st1, &cur, &at, nullptr), "null out_hptrs rejected");
    CHECK(g_h2d_calls == 0 && g_record_calls == 0, "null args must perform 0 H2D/records");

    // ---- 4. stream capture rejection ----
    g_capturing = true;
    mock_reset();
    CHECK(!sym_pp_drw2b_combo_stage16(0, hpd, 4, apos, aturn, g_st1, &cur, &at, &hptrs), "stage16 must reject capture");
    CHECK(g_h2d_calls == 0 && g_record_calls == 0, "capture rejection must do 0 H2D/records");
    g_capturing = false;

    // ---- 5. event record failure poisons slot fail-closed ----
    mock_reset();
    float* hb1 = sym_pp_drw2b_combo_begin(1);
    CHECK(hb1 == hbuf[1] && g_sync_calls == 0, "slot 1 unarmed after prior combo_begin(3)");
    g_fail_event_record = true;
    mock_reset();
    CHECK(!sym_pp_drw2b_combo_stage16(1, hpd, 4, apos, aturn, g_st1, &cur, &at, &hptrs), "record failure must fail stage16");
    CHECK(g_h2d_calls == 1, "H2D occurs before failing record");
    g_fail_event_record = false;
    CHECK(g_rt.drw2b_combo_unusable[1], "record failure must poison slot 1");
    mock_reset();
    CHECK(!sym_pp_drw2b_combo_stage16(1, hpd, 4, apos, aturn, g_st1, &cur, &at, &hptrs), "poisoned slot 1 must fail closed");
    CHECK(g_h2d_calls == 0 && g_record_calls == 0, "poisoned slot must do 0 H2D/records");

    // ---- 6. D2H unarmed wait idempotency ----
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(0), "d2h_wait(0) unarmed must return true");
    CHECK(g_sync_calls == 0, "unarmed d2h_wait must not sync");
    CHECK(sym_pp_drw2b_d2h_wait(1), "d2h_wait(1) unarmed must return true");
    CHECK(g_sync_calls == 0, "unarmed d2h_wait(1) must not sync");

    // ---- 7. D2H async exact 4-op ordering on dma_st[1] ----
    uint8_t d_src[64], h_dst[64];
    for (int i = 0; i < 64; ++i) { d_src[i] = uint8_t(0xA5 ^ i); h_dst[i] = 0; }
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_async(0, h_dst, d_src, 64, g_st1), "d2h_async(0) must succeed");
    CHECK(g_d2h_calls == 1 && g_last_d2h_bytes == 64, "d2h_async must issue 1 D2H of 64 bytes");
    CHECK(g_last_d2h_dst == h_dst && g_last_d2h_src == d_src, "d2h src/dst mismatch");
    CHECK(g_last_d2h_stream == g_rt.dma_st[1], "d2h memcpy must run on rt.dma_st[1]");
    for (int i = 0; i < 64; ++i) CHECK(h_dst[i] == uint8_t(0xA5 ^ i), "d2h data mismatch");
    CHECK(g_ops.size() == 4, "d2h_async must issue exactly 4 stream ops");
    CHECK(g_ops[0].kind == 1 && g_ops[0].ptr == g_rt.ev_drw2b_d2h_ready[0] && g_ops[0].stream == g_st1,
          "op0 must be record ready on st1");
    CHECK(g_ops[1].kind == 2 && g_ops[1].ptr == g_rt.ev_drw2b_d2h_ready[0] && g_ops[1].stream == g_rt.dma_st[1],
          "op1 must be wait ready on dma_st[1]");
    CHECK(g_ops[2].kind == 3 && g_ops[2].stream == g_rt.dma_st[1] && g_ops[2].bytes == 64 && g_ops[2].memkind == 2,
          "op2 must be D2H memcpy on dma_st[1]");
    CHECK(g_ops[3].kind == 1 && g_ops[3].ptr == g_rt.ev_drw2b_d2h_done[0] && g_ops[3].stream == g_rt.dma_st[1],
          "op3 must be record done on dma_st[1]");
    CHECK(g_rt.ev_drw2b_d2h_armed[0], "d2h_async must arm slot 0");
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(0), "d2h_wait(0) must succeed");
    CHECK(g_sync_calls == 1 && g_last_sync_event == g_rt.ev_drw2b_d2h_done[0], "d2h_wait must sync done[0]");
    CHECK(!g_rt.ev_drw2b_d2h_armed[0], "d2h_wait must disarm slot 0");
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(0), "d2h_wait(0) second call idempotent");
    CHECK(g_sync_calls == 0, "second d2h_wait must not sync");

    // ---- 8. D2H slot 1 independent ----
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_async(1, h_dst, d_src, 64, g_st1), "d2h_async(1) must succeed");
    CHECK(g_ops.size() == 4 && g_ops[0].ptr == g_rt.ev_drw2b_d2h_ready[1] && g_ops[3].ptr == g_rt.ev_drw2b_d2h_done[1],
          "slot 1 must use slot 1 events");
    CHECK(g_rt.ev_drw2b_d2h_armed[1], "slot 1 armed");
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(0), "wait slot 0 unarmed");
    CHECK(g_sync_calls == 0, "wait slot 0 must not touch slot 1");
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(1), "wait slot 1");
    CHECK(g_sync_calls == 1 && g_last_sync_event == g_rt.ev_drw2b_d2h_done[1], "wait slot 1 must sync done[1]");
    CHECK(!g_rt.ev_drw2b_d2h_armed[1], "wait slot 1 must disarm slot 1");

    // ---- 9. D2H capture rejection & degenerate args ----
    g_capturing = true;
    mock_reset();
    CHECK(!sym_pp_drw2b_d2h_async(0, h_dst, d_src, 64, g_st1), "d2h_async must reject capture");
    CHECK(g_ops.empty() && g_d2h_calls == 0, "capture rejection must do 0 ops");
    g_capturing = false;
    mock_reset();
    CHECK(!sym_pp_drw2b_d2h_async(0, h_dst, d_src, 0, g_st1), "bytes==0 rejected");
    CHECK(!sym_pp_drw2b_d2h_async(0, nullptr, d_src, 64, g_st1), "null h_dst rejected");
    CHECK(!sym_pp_drw2b_d2h_async(0, h_dst, nullptr, 64, g_st1), "null d_dst rejected");
    CHECK(!sym_pp_drw2b_d2h_async(0, h_dst, d_src, 64, nullptr), "null st1 rejected");
    CHECK(g_ops.empty(), "degenerate d2h must do 0 ops");

    // ---- 10. D2H memcpy failure leaves slot unarmed (no hanging wait) ----
    g_fail_d2h_copy = true;
    mock_reset();
    CHECK(!sym_pp_drw2b_d2h_async(0, h_dst, d_src, 64, g_st1), "D2H memcpy failure must return false");
    g_fail_d2h_copy = false;
    CHECK(!g_rt.ev_drw2b_d2h_armed[0], "failed d2h_async must leave slot 0 unarmed");
    mock_reset();
    CHECK(sym_pp_drw2b_d2h_wait(0), "d2h_wait after failed async must succeed");
    CHECK(g_sync_calls == 0, "d2h_wait after failed async must not sync");

    std::printf("R3_COMBO_D2H_ORACLE_OK\n");
    return 0;
}
'''
    )
    return compile_cached_cpp(cpp, "x35b_r3_combo", _UBSAN_FLAGS)


def _parse_guard_fields(guard_src: str) -> Optional[List[Tuple[str, str, str]]]:
    """Parse simple aggregate fields of Drw2bComboPtrGuard -> [(name, type, init_expr)]."""
    lb = guard_src.find("{")
    rb = match_delim(guard_src, lb, "{", "}")
    if lb < 0 or rb < 0:
        return None
    body = guard_src[lb + 1:rb]
    segs: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in body:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == ";" and depth == 0:
            segs.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    fields: List[Tuple[str, str, str]] = []
    for seg in segs:
        s = norm_ws(seg)
        if not s or "~" in s or "(" in s or s.startswith(("if", "return", "struct", "public", "private")):
            continue
        # strip default initializer
        head = s.split("=", 1)[0].strip()
        m = re.match(r"^([A-Za-z_][\w\s:<>\*]*?)\s+([A-Za-z_]\w*)$", head)
        if not m:
            continue
        ty, name = norm_ws(m.group(1)), m.group(2)
        if "Qwen4" in ty and "*" in ty:
            init = "&q4"
        elif "long long" in ty and "*" in ty:
            init = "old_at"
        elif "float" in ty and "*" in ty:
            init = "old_cur"
        elif "bool" in ty:
            init = "guard_active"
        else:
            return None
        fields.append((name, ty, init))
    return fields if fields else None


def run_guard_raii_test(seams_src: str) -> Tuple[bool, str]:
    view = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    fn = extract_function(view, DRW2B_FN)
    if fn is None:
        return False, f"live source missing {DRW2B_FN}"
    gsp = extract_struct_span(fn, "Drw2bComboPtrGuard")
    if gsp is None:
        return False, "live source missing Drw2bComboPtrGuard"
    guard_src = gsp[2].rstrip()
    if not guard_src.endswith(";"):
        guard_src += ";"
    fields = _parse_guard_fields(guard_src)
    if not fields:
        return False, "unable to parse Drw2bComboPtrGuard fields"
    has_active = any(n == "active" for n, _, _ in fields)

    def init_list(active_value: str) -> str:
        parts = []
        for name, _ty, expr in fields:
            if name == "active":
                parts.append(f".{name} = {active_value}")
            else:
                parts.append(f".{name} = {expr}")
        return "Drw2bComboPtrGuard g{ " + ", ".join(parts) + " };"

    inactive_check = ""
    if has_active:
        inactive_check = f'''
    q4.cur_ = new_cur_buf; q4.at_ = new_at_buf;
    {{
        {init_list("false")}
    }}
    if (q4.cur_ != new_cur_buf || q4.at_ != new_at_buf) {{
        std::fprintf(stderr, "RAII inactive guard must not restore\\n");
        return 1;
    }}
'''
    cpp = f'''
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
struct Qwen4 {{ float* cur_; long long* at_; }};
{guard_src}
int main() {{
    float dummy_cur = 0.0f;
    long long dummy_at = 0;
    float new_cur_buf[4] = {{0, 0, 0, 0}};
    long long new_at_buf[4] = {{0, 0, 0, 0}};
    Qwen4 q4{{&dummy_cur, &dummy_at}};
    float* old_cur = q4.cur_;
    long long* old_at = q4.at_;
    bool guard_active = true;
    if (!guard_active) return 2;
    {{
        {init_list("true")}
        q4.cur_ = new_cur_buf;
        q4.at_ = new_at_buf;
    }}
    if (q4.cur_ != old_cur || q4.at_ != old_at) {{
        std::fprintf(stderr, "RAII normal-exit restore failed\\n");
        return 1;
    }}
    bool threw = false;
    try {{
        {init_list("true")}
        q4.cur_ = new_cur_buf;
        q4.at_ = new_at_buf;
        throw std::runtime_error("boom");
    }} catch (...) {{ threw = true; }}
    if (!threw) return 1;
    if (q4.cur_ != old_cur || q4.at_ != old_at) {{
        std::fprintf(stderr, "RAII exception restore failed\\n");
        return 1;
    }}
    {inactive_check}
    std::printf("R3_GUARD_RAII_OK\\n");
    return 0;
}}
'''
    exe, err = compile_cached_cpp(cpp, "x35b_r3_guard", _UBSAN_FLAGS)
    if exe is None:
        return False, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        return False, f"guard harness failed rc={r.returncode}: {r.stdout} {r.stderr}"
    return True, r.stdout.strip()


def run_gate_expr_test(seams_src: str) -> Tuple[bool, str]:
    view = strip_comments(preprocess_view(seams_src, {"__MUSA_BUILD__": 1}))
    fn = extract_function(view, DRW2B_FN)
    if fn is None:
        return False, f"live source missing {DRW2B_FN}"
    m = re.search(r"(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]*musa_drw2b_d2h_stream_enabled[^;]*);", fn)
    if not m:
        # Accept inline if(...) guard by taking the clause around the env call
        mg = re.search(r"\bmusa_drw2b_d2h_stream_enabled\s*\(", fn)
        if not mg:
            return False, "no musa_drw2b_d2h_stream_enabled usage"
        expr = enclosing_clause(fn, mg.start(), 500, 500)
        expr = re.sub(r"^\s*if\s*\(", "", expr.strip())
        # strip trailing ')' if unbalanced
        expr = expr.strip()
    else:
        expr = m.group(2).strip()
    idents = set(re.findall(r"\b[A-Za-z_]\w*\b", expr))
    known = {
        "musa_drw2b_d2h_stream_enabled", "allow_graph", "dev_idx", "drw2b_prof",
        "active", "e", "device_", "sym_pp_is_ready", "true", "false",
    }
    unknown = idents - known
    if unknown:
        return False, f"gate expression has unexpected identifiers: {sorted(unknown)}"
    cpp = f'''
#include <cstdio>
struct Prof {{ bool active; }};
struct Qwen4 {{ int device_ = 1; }};
static bool musa_drw2b_d2h_stream_enabled() {{ return true; }}
int main() {{
    bool allow_graph = false;
    int dev_idx = 1;
    Prof drw2b_prof{{false}};
    Qwen4 e_obj{{1}};
    Qwen4* e = &e_obj;
    (void)e;
    auto eval = [&]() -> bool {{ return ({expr}); }};
    bool ok = true;
    if (!eval()) ok = false;                          // eager, dev 1, prof off -> true
    allow_graph = true;
    if (eval()) ok = false;
    allow_graph = false;
    drw2b_prof.active = true;
    if (eval()) ok = false;
    drw2b_prof.active = false;
    dev_idx = 0;
    if (eval()) ok = false;
    dev_idx = 1;
    if (!eval()) ok = false;
    std::printf("R3_GATE_EXPR_OK\\n");
    return ok ? 0 : 1;
}}
'''
    exe, err = compile_cached_cpp(cpp, "x35b_r3_gate", _UBSAN_FLAGS)
    if exe is None:
        return False, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        return False, f"gate expr oracle failed rc={r.returncode}: {r.stdout} {r.stderr}"
    return True, r.stdout.strip()


# ---------------------------------------------------------------------------
# R4 adversarial single-fault mutants
# ---------------------------------------------------------------------------

def _apply_fn(src: str, name: str, transform) -> Optional[str]:
    sp = find_function_span(src, name)
    if sp is None:
        return None
    s, e, fn = sp
    nf = transform(fn)
    if nf is None or nf == fn:
        return None
    return src[:s] + nf + src[e:]


def build_mutants(hpp_src: str, hip_src: str, seams_src: str) -> List[Tuple[str, Optional[str], Optional[str], Optional[str], str]]:
    """Return list of (name, mut_hpp, mut_hip, mut_seams, expected_rule_id)."""
    muts: List[Tuple[str, Optional[str], Optional[str], Optional[str], str]] = []

    def add(name: str, h: Optional[str], p: Optional[str], s: Optional[str], expected: str) -> None:
        if h is None and p is None and s is None:
            raise AssertionError(f"mutant {name}: anchor not found or no-op")
        muts.append((name, h, p, s, expected))

    # --- seams env functions ---
    def mut_seams_fn(fn_name: str, transform) -> Optional[str]:
        return _apply_fn(seams_src, fn_name, transform)

    add("M01_ENV_COMBO_DEFAULT_TRUE",
        None, None,
        mut_seams_fn(COMBO_ENV_FN, lambda f: re.sub(
            r"if\s*\([^;{}]*!\s*v[^;{}]*\)\s*return\s+false\s*;",
            "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return true;",
            f, count=1) if re.search(r"if\s*\([^;{}]*!\s*v[^;{}]*\)\s*return\s+false\s*;", f) else None),
        "R1_ENV_COMBO_DEFAULT_BAD")
    add("M02_ENV_COMBO_NO_ABORT",
        None, None,
        mut_seams_fn(COMBO_ENV_FN, lambda f: re.sub(
            r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1)
            if re.search(r"\b(?:std::)?abort\s*\(\s*\)", f) else None),
        "R1_ENV_COMBO_ABORT_MISSING")
    add("M03_ENV_COMBO_WRONG_VAR",
        None, None,
        mut_seams_fn(COMBO_ENV_FN, lambda f: f.replace(COMBO_ENV_VAR, "HERD_WRONG_COMBO_ENV")
                     if COMBO_ENV_VAR in f else None),
        "R1_ENV_COMBO_VAR_MISSING")
    add("M04_ENV_COMBO_NO_STDERR",
        None, None,
        mut_seams_fn(COMBO_ENV_FN, lambda f: re.sub(
            r"\b(?:std::)?fprintf\s*\(\s*stderr[\s\S]*?\)\s*;", ";", f, count=1)
            if re.search(r"fprintf\s*\(\s*stderr", f) else None),
        "R1_ENV_COMBO_STDERR_MISSING")
    add("M05_ENV_D2H_DEFAULT_TRUE",
        None, None,
        mut_seams_fn(D2H_ENV_FN, lambda f: re.sub(
            r"if\s*\([^;{}]*!\s*v[^;{}]*\)\s*return\s+false\s*;",
            "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return true;",
            f, count=1) if re.search(r"if\s*\([^;{}]*!\s*v[^;{}]*\)\s*return\s+false\s*;", f) else None),
        "R1_ENV_D2H_DEFAULT_BAD")
    add("M06_ENV_D2H_NO_ABORT",
        None, None,
        mut_seams_fn(D2H_ENV_FN, lambda f: re.sub(
            r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1)
            if re.search(r"\b(?:std::)?abort\s*\(\s*\)", f) else None),
        "R1_ENV_D2H_ABORT_MISSING")

    # --- hip combo_stage16 mutants ---
    def mut_hip_fn(fn_name: str, transform) -> Optional[str]:
        return _apply_fn(hip_src, fn_name, transform)

    add("M07_HIP_STAGE16_NO_CAPTURE",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: f.replace("cudaStreamIsCapturing", "cudaStubIsCapturingX")
                   if "cudaStreamIsCapturing" in f else None),
        None, "R1_STAGE16_CAPTURE_MISSING")
    add("M08_HIP_STAGE16_NO_COUNT_HI",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(r"\bcount\s*>\s*16\b", "false", f, count=1)
                   if re.search(r"\bcount\s*>\s*16\b", f) else None),
        None, "R1_STAGE16_BOUNDS_MISSING")
    add("M09_HIP_STAGE16_NO_COUNT_LO",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(r"\bcount\s*<\s*1\b", "false", f, count=1)
                   if re.search(r"\bcount\s*<\s*1\b", f) else None),
        None, "R1_STAGE16_BOUNDS_MISSING")
    add("M10_HIP_STAGE16_NO_NULLFILL",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(
                       r"for\s*\([^)]*k\s*=\s*count[^)]*<\s*16[^)]*\)\s*hp\s*\[[^\]]*\]\s*=\s*nullptr\s*;",
                       ";", f, count=1)
                   if re.search(r"for\s*\([^)]*k\s*=\s*count[^)]*<\s*16[^)]*\)\s*hp\s*\[[^\]]*\]\s*=\s*nullptr\s*;", f)
                   else None),
        None, "R1_STAGE16_NULLFILL_MISSING")
    add("M11_HIP_STAGE16_NO_POISON",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(r"\b\w*drw2b_combo_unusable\s*\[[^\]]*\]\s*=\s*true\s*;", ";", f, count=1)
                   if re.search(r"\b\w*drw2b_combo_unusable\s*\[[^\]]*\]\s*=\s*true\s*;", f) else None),
        None, "R1_STAGE16_POISON_MISSING")
    add("M12_HIP_STAGE16_WRONG_H2D_SIZE",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(
                       r"(cudaMemcpyAsync\s*\([^,]+,[^,]+,\s*)[^,]+(,\s*cudaMemcpyHostToDevice)",
                       r"\1131072\2", f, count=1)
                   if re.search(r"cudaMemcpyAsync\s*\([^,]+,[^,]+,\s*[^,]+,\s*cudaMemcpyHostToDevice", f) else None),
        None, "R1_STAGE16_H2D_SIZE_BAD")
    add("M13_HIP_STAGE16_DOUBLE_H2D",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: f.replace(
                       "return true;",
                       "(void)cudaMemcpyAsync(d_base, h_base, kDrw2bComboBytes, cudaMemcpyHostToDevice, s1); return true;",
                       1) if "cudaMemcpyHostToDevice" in f else None),
        None, "R1_STAGE16_H2D_COUNT_BAD")
    add("M14_HIP_STAGE16_NO_UNUSABLE_CHECK",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(
                       r"if\s*\([^;{}]*drw2b_combo_unusable[^;{}]*\)\s*return\s+false\s*;",
                       ";", f, count=1)
                   if re.search(r"if\s*\([^;{}]*drw2b_combo_unusable[^;{}]*\)\s*return\s+false\s*;", f) else None),
        None, "R1_STAGE16_UNUSABLE_MISSING")
    add("M15_HIP_CLEANUP_NO_FREE",
        None,
        _apply_fn(hip_src, "sym_cleanup_all",
                  lambda f: re.sub(r"cudaFree\s*\(\s*rt\.d_drw2b_combo\s*\[[^\]]*\]\s*\)",
                                   "(void)0", f, count=1)
                  if re.search(r"cudaFree\s*\(\s*rt\.d_drw2b_combo", f) else None),
        None, "R1_HIP_CLEANUP_MISSING")
    add("M16_HIP_RT_MISSING_D2H_DONE",
        None,
        re.sub(r"\n\s*cudaEvent_t\s+ev_drw2b_d2h_done\s*\[\s*2\s*\][^;]*;", "", hip_src, count=1)
        if re.search(r"cudaEvent_t\s+ev_drw2b_d2h_done\s*\[\s*2\s*\]", hip_src) else None,
        None, "R1_HIP_RT_FIELDS_MISSING")
    add("M17_HIP_D2H_NO_CAPTURE",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async",
                   lambda f: f.replace("cudaStreamIsCapturing", "cudaStubIsCapturingX")
                   if "cudaStreamIsCapturing" in f else None),
        None, "R1_D2H_CAPTURE_MISSING")
    add("M18_HIP_D2H_NO_STREAM_WAIT",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async",
                   lambda f: f.replace("cudaStreamWaitEvent", "cudaStubWaitEventX")
                   if "cudaStreamWaitEvent" in f else None),
        None, "R1_D2H_WAIT_EVENT_MISSING")
    add("M19_HIP_D2H_WRONG_MEMCPY_DIR",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async",
                   lambda f: f.replace("cudaMemcpyDeviceToHost", "cudaMemcpyHostToDevice", 1)
                   if "cudaMemcpyDeviceToHost" in f else None),
        None, "R1_D2H_MEMCPY_DIR_BAD")
    add("M20_HIP_D2H_MEMCPY_ON_ST1",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async",
                   lambda f: re.sub(
                       r"(cudaMemcpyAsync\s*\([^;]*cudaMemcpyDeviceToHost\s*,\s*)rt\.dma_st\s*\[\s*1\s*\]",
                       r"\1s1", f, count=1)
                   if re.search(r"cudaMemcpyAsync\s*\([^;]*cudaMemcpyDeviceToHost\s*,\s*rt\.dma_st\s*\[\s*1\s*\]", f)
                   else None),
        None, "R1_D2H_STREAM_WRONG")

    def _swap_wait_copy(f: str) -> Optional[str]:
        mw = re.search(r"cudaStreamWaitEvent\s*\([^;]*?\)\s*!=\s*cudaSuccess", f)
        mc = re.search(r"cudaMemcpyAsync\s*\([^;]*?\)\s*!=\s*cudaSuccess", f)
        if not mw or not mc or mw.start() >= mc.start():
            return None
        return f[:mw.start()] + mc.group(0) + f[mw.end():mc.start()] + mw.group(0) + f[mc.end():]

    add("M21_HIP_D2H_ORDER_SWAPPED",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async", _swap_wait_copy),
        None, "R1_D2H_ORDER_BAD")
    add("M22_HIP_D2H_NO_ARM",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_async",
                   lambda f: re.sub(r"(ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*)true", r"\1false", f, count=1)
                   if re.search(r"ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*true", f) else None),
        None, "R1_D2H_ARM_MISSING")
    add("M23_HIP_D2H_WAIT_NO_SYNC",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_wait",
                   lambda f: f.replace("cudaEventSynchronize", "cudaStubEventSyncX")
                   if "cudaEventSynchronize" in f else None),
        None, "R1_D2H_WAIT_FN_BAD")
    add("M24_HIP_D2H_WAIT_NO_DISARM",
        None,
        mut_hip_fn("sym_pp_drw2b_d2h_wait",
                   lambda f: re.sub(r"ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*false\s*;", ";", f)
                   if re.search(r"ev_drw2b_d2h_armed\s*\[[^\]]*\]\s*=\s*false\s*;", f) else None),
        None, "R1_D2H_WAIT_FN_BAD")

    # --- hpp fallback mutants ---
    add("M25_HPP_FALLBACK_MISSING_D2H_WAIT",
        re.sub(r"\n[^\n]*inline\s+bool\s+sym_pp_drw2b_d2h_wait\s*\([^\n]*\n", "\n", hpp_src, count=1)
        if re.search(r"inline\s+bool\s+sym_pp_drw2b_d2h_wait\s*\(", hpp_src) else None,
        None, None, "R1_HPP_D2H_WAIT_BAD")
    add("M26_HPP_FALLBACK_BEGIN_NOT_INERT",
        re.sub(r"(inline\s+float\s*\*\s*sym_pp_drw2b_combo_begin\s*\([^)]*\)\s*noexcept\s*\{\s*)return\s+nullptr\s*;",
               r"\1return reinterpret_cast<float*>(1);", hpp_src, count=1)
        if re.search(r"inline\s+float\s*\*\s*sym_pp_drw2b_combo_begin", hpp_src) else None,
        None, None, "R1_HPP_FALLBACK_BEGIN_INERT")

    # --- seams mutants ---
    add("M27_SEAMS_D2H_GATE_DROP_ALLOW_GRAPH",
        None, None,
        _apply_fn(seams_src, DRW2B_FN,
                  lambda f: re.sub(r"!\s*allow_graph\s*&&\s*", "", f, count=1)
                  if re.search(r"!\s*allow_graph\s*&&", f) else None),
        "R1_SEAMS_D2H_GATE_MISSING")
    add("M28_SEAMS_D2H_GATE_DROP_PROF",
        None, None,
        _apply_fn(seams_src, DRW2B_FN,
                  lambda f: re.sub(r"&&\s*!\s*drw2b_prof\s*\.\s*active", "", f, count=1)
                  if re.search(r"!\s*drw2b_prof\s*\.\s*active", f) else None),
        "R1_SEAMS_D2H_GATE_MISSING")
    add("M29_SEAMS_RAII_NO_RESTORE_CUR",
        None, None,
        _apply_fn(seams_src, DRW2B_FN,
                  lambda f: re.sub(r"q4->cur_\s*=\s*saved_cur\s*;", ";", f, count=1)
                  if re.search(r"q4->cur_\s*=\s*saved_cur\s*;", f) else None),
        "R1_SEAMS_RAII_GUARD_MISSING")
    add("M30_SEAMS_D2H_WAIT_CALL_REMOVED",
        None, None,
        re.sub(r"[^\n]*sym_pp_drw2b_d2h_wait\s*\([^\n]*\n", "\n", seams_src, count=1)
        if re.search(r"sym_pp_drw2b_d2h_wait\s*\(", seams_src) else None,
        "R1_SEAMS_D2H_WAIT_AFTER_DRAFT_MISSING")
    add("M31_SEAMS_COMBO_PATH_REMOVED",
        None, None,
        _apply_fn(seams_src, DRW2B_FN,
                  lambda f: f.replace(COMBO_ENV_FN, "false")
                  if COMBO_ENV_FN in f else None),
        "R1_SEAMS_COMBO_PATH_MISSING")
    add("M32_SEAMS_FALLBACK_HPTRS16_REMOVED",
        None, None,
        _apply_fn(seams_src, DRW2B_FN,
                  lambda f: f.replace("sym_pp_stage_drw2b_hptrs16(", "sym_pp_stage_stub16(")
                  if "sym_pp_stage_drw2b_hptrs16(" in f else None),
        "R1_SEAMS_FALLBACK_H2D_REMOVED")
    add("M33_SEAMS_HOST_PROF_WRONG_GATE",
        None, None,
        _apply_fn(seams_src, STAGE0_FN,
                  lambda f: re.sub(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'",
                                   "v[0] == '1'", f, count=1)
                  if re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'", f) else None),
        "R1_SEAMS_HOST_PROF_BAD")
    add("M34_SEAMS_HOST_PROF_ANCHOR_BROKEN",
        None, None,
        _apply_fn(seams_src, STAGE0_FN,
                  lambda f: f.replace(
                      "cudaMemcpyAsync(e0->cur_, h_r, cur_bytes, cudaMemcpyHostToDevice, st0)",
                      "cudaMemcpyAsync(e0->cur_, h_r, r_bytes, cudaMemcpyHostToDevice, st0)", 1)
                  if "cudaMemcpyAsync(e0->cur_, h_r, cur_bytes, cudaMemcpyHostToDevice, st0)" in f else None),
        "R1_SEAMS_HOST_PROF_BAD")
    add("M35_HIP_COMBO_BEGIN_NO_SYNC",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_begin",
                   lambda f: f.replace("cudaEventSynchronize", "cudaStubEventSyncX")
                   if "cudaEventSynchronize" in f else None),
        None, "R1_COMBO_BEGIN_FN_BAD")
    add("M36_HIP_STAGE16_NO_LOW_BOUND",
        None,
        mut_hip_fn("sym_pp_drw2b_combo_stage16",
                   lambda f: re.sub(r"\bcount\s*<\s*1\b", "false", f, count=1)
                   if re.search(r"\bcount\s*<\s*1\b", f) else None),
        None, "R1_STAGE16_BOUNDS_MISSING")
    return muts


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestWaveX35bDrw2bComboAndD2h(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = HPP.read_text()
        cls.hip_src = HIP.read_text()
        cls.seams_src = SEAMS.read_text()

    def test_r1_static_safety_contract_audit(self) -> None:
        errs = audit_all(self.hpp_src, self.hip_src, self.seams_src)
        if errs:
            msg = "\n".join(f"  - [{rid}] {detail}" for rid, detail in errs)
            self.fail(f"Wave X35-B R1 static audit failed ({len(errs)} issues):\n{msg}")

    def test_r2_env_fail_closed_cct_dual(self) -> None:
        for fn_name, var_name, def_on in (
            (COMBO_ENV_FN, COMBO_ENV_VAR, False),
            (D2H_ENV_FN, D2H_ENV_VAR, False),
        ):
            ok, msg = run_env_cct(self.seams_src, fn_name, var_name, default_on=def_on)
            self.assertTrue(ok, f"{fn_name}/{var_name} env CCT failed:\n{msg}")

    def test_r3_combo_and_d2h_ubsan_runtime_oracle(self) -> None:
        exe, err = build_r3_combo_harness(self.hip_src)
        self.assertIsNotNone(exe, f"R3 combo/d2h harness build failed:\n{err}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0,
                         f"R3 combo/d2h oracle failed rc={r.returncode}:\nstdout={r.stdout}\nstderr={r.stderr}")
        self.assertIn("R3_COMBO_D2H_ORACLE_OK", r.stdout)

    def test_r3_guard_raii_and_gate_expression_oracles(self) -> None:
        ok, msg = run_guard_raii_test(self.seams_src)
        self.assertTrue(ok, f"R3 Drw2bComboPtrGuard RAII oracle failed: {msg}")
        ok2, msg2 = run_gate_expr_test(self.seams_src)
        self.assertTrue(ok2, f"R3 D2H gate expression oracle failed: {msg2}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        muts = build_mutants(self.hpp_src, self.hip_src, self.seams_src)
        self.assertGreaterEqual(len(muts), 16, f"need >=16 mutants, built {len(muts)}")
        survivors: List[str] = []
        for name, mh, mp, ms, expected in muts:
            h = mh if mh is not None else self.hpp_src
            p = mp if mp is not None else self.hip_src
            s = ms if ms is not None else self.seams_src
            errs = audit_all(h, p, s)
            ids = {rid for rid, _ in errs}
            if expected not in ids:
                survivors.append(f"{name}: expected {expected}, got {sorted(ids)}")
        self.assertFalse(survivors, "Surviving mutants:\n" + "\n".join("  " + x for x in survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
