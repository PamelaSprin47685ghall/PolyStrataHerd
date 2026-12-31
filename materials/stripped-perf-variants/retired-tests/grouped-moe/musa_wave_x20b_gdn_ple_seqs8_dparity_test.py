#!/usr/bin/env python3
"""Wave X20-B independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Covers Wave X20-B:
  R1  Static contract audit on gdn_leap_gpu.hpp + gdn_leap.hip:
      - step_seqs_fused header gains trailing `const std::uint8_t* d_parity = nullptr`;
      - legacy seqs4 dparity declarations preserved;
      - new conv_norm_gates_seqs{4,8}_dparity kernels flip banks from d_parity[seq]
        and pass alt bank as snap ONLY under `rows == 2 && alt != nullptr` (rows==1 never
        contaminates bank0);
      - new seqs8_dparity head kernel: __launch_bounds__(512,2), WRITE_Q8/WRITE_PH128
        static_assert mutex, d_parity bank flip, snaps=(rows==2 && alt_base) guard, body call
        template <false, WRITE_Q8, false, 0, WRITE_PH128>;
      - new ple_seqs8_dparity kernel + host launcher (seqs.n<=8, pack_seq_batch8);
      - step_seqs_fused fail-closed d_parity require_arg + seqs4/seqs8 dparity dispatch
        with conv-before-head ordering and old non-dparity paths preserved.
  R2  Static contract audit on seams_qwen4.cpp:
      - PLE rows_of_ dparity path widened to n<=16 / batch.n<=8 with seqs4-vs-seqs8 split;
      - generic GDN rows_of_ path computes d_parity via resolve_packed_dparity_ptr(e)
        gated by gdn_split_v_off && conv.n in [1..8] && !(conv.n==1 && conv.rows[0]==1)
        and passes it as trailing argument to step_seqs_fused;
      - HERD_MUSA_PROFILE_GDN supports n==16 and prof_gdn_cnt array has >=17 entries.
  R3  C++20 UBSan behavioral oracle: 8 slots x 3 state kinds (GDN past, GDN state, PLE hist)
      x 64 beats, mixed wlen/kept/hit/miss/wlen==1&parity==1 adversarial patterns;
      dparity 2-bank ping-pong must be bitwise 0-ULP identical to D2D-restore baseline
      after every beat and after final re-home, and must never write alt bank when wlen==1.
  R4  19 single-fault mutants on a clean canonical fixture, each killed by its exact rule id.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
GDN_HPP = ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_Q4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"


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


def _match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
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


def split_top_level(s: str, sep: str = ",") -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str: Optional[str] = None
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(s[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            cur.append(ch)
            i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail or out:
        out.append(tail)
    return out


def _decl_start(src: str, pos: int) -> int:
    """Scan backward to the start of a top-level declaration/definition."""
    i = pos - 1
    depth = 0
    while i >= 0:
        ch = src[i]
        if ch == "}":
            if depth == 0:
                return i + 1
            depth += 1
        elif ch == "{":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    return i + 1
            else:
                return i + 1
        elif ch == ";" and depth == 0:
            return i + 1
        i -= 1
    return 0


def _scan_calls_or_defs(src: str, name: str) -> List[Dict]:
    """Find every `name [<template>] [<<<launch>>>] (args)` occurrence in stripped source."""
    res: List[Dict] = []
    n = len(src)
    for m in re.finditer(r"\b" + re.escape(name) + r"\b", src):
        pos = m.start()
        j = m.end()
        while j < n and src[j].isspace():
            j += 1
        tmpl: Optional[str] = None
        if j < n and src[j] == "<" and not (j + 1 < n and src[j + 1] in ("<", "=")):
            depth = 0
            k = j
            in_str: Optional[str] = None
            while k < n:
                ch = src[k]
                if in_str:
                    if ch == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if ch == in_str:
                        in_str = None
                elif ch in ('"', "'"):
                    in_str = ch
                elif ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            if k < n and depth == 0:
                tmpl = src[j + 1:k].strip()
                j = k + 1
                while j < n and src[j].isspace():
                    j += 1
        launch: Optional[str] = None
        if src.startswith("<<<", j):
            end = src.find(">>>", j + 3)
            if end < 0:
                continue
            launch = src[j + 3:end].strip()
            j = end + 3
            while j < n and src[j].isspace():
                j += 1
        if j >= n or src[j] != "(":
            continue
        close = _match_pair(src, j, "(", ")")
        if close < 0:
            continue
        args_str = src[j + 1:close]
        args = split_top_level(args_str) if args_str.strip() else []
        k = close + 1
        while k < n and src[k].isspace():
            k += 1
        term: Optional[str] = None
        if k < n and src[k] in "{};":
            term = src[k]
        before = src[max(0, pos - 120):pos]
        res.append({
            "pos": pos,
            "tmpl": tmpl,
            "launch": launch,
            "args_str": args_str,
            "args": args,
            "close": close,
            "term": term,
            "before": before,
        })
    return res


def find_def(src: str, name: str) -> Optional[Dict]:
    for e in _scan_calls_or_defs(src, name):
        if e["term"] != "{":
            continue
        if re.search(r"(?:\.|->)\s*$", e["before"]):
            continue
        start = _decl_start(src, e["pos"])
        hdr = src[start:e["pos"]].strip()
        if not re.search(r"\b(?:void|bool|int|float|double|__global__|template|std::[\w:<>]+)\b", hdr):
            continue
        open_brace = e["close"] + 1
        while open_brace < len(src) and src[open_brace].isspace():
            open_brace += 1
        if open_brace >= len(src) or src[open_brace] != "{":
            continue
        close_brace = _match_pair(src, open_brace, "{", "}")
        if close_brace < 0:
            continue
        m_tp = re.search(r"\btemplate\s*<([^>]*)>", hdr)
        tparams = m_tp.group(1).strip() if m_tp else ""
        return {
            "header": hdr,
            "tparams": tparams,
            "args": e["args"],
            "args_str": e["args_str"],
            "body": src[open_brace + 1:close_brace],
            "pos": e["pos"],
            "open_brace": open_brace,
            "close_brace": close_brace,
        }
    return None


def find_decl(src: str, name: str) -> List[Dict]:
    out: List[Dict] = []
    for e in _scan_calls_or_defs(src, name):
        if e["term"] != ";":
            continue
        if re.search(r"(?:\.|->|\breturn\b|,|=)\s*$", e["before"]):
            continue
        start = _decl_start(src, e["pos"])
        hdr = src[start:e["pos"]].strip()
        if not re.search(r"\b(?:void|bool|int|float|double|std::[\w:<>]+)\b", hdr):
            continue
        out.append({
            "header": hdr,
            "args": e["args"],
            "args_str": e["args_str"],
            "pos": e["pos"],
        })
    return out


def find_calls(src: str, name: str) -> List[Dict]:
    out: List[Dict] = []
    for e in _scan_calls_or_defs(src, name):
        if e["term"] == "{":
            continue
        if re.search(r"(?:\.|->)\s*$", e["before"]):
            continue
        if re.search(r"\b(?:void|__global__|bool|int|float|double|std::[\w:<>]+)\s+$", e["before"]):
            continue
        out.append(e)
    return out


def _find_if_conditions(body: str) -> List[str]:
    conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", body):
        op = body.find("(", m.start())
        cl = _match_pair(body, op, "(", ")")
        if cl > op:
            conds.append(body[op + 1:cl])
    return conds


# =============================================================================
# R1 static audit: gdn_leap_gpu.hpp + gdn_leap.hip
# =============================================================================

def audit_r1_static(hpp_raw: str, hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp = strip_comments(hpp_raw)
    hip = strip_comments(hip_raw)

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # ---- gdn_leap_gpu.hpp ----
    sf_decls = find_decl(hpp, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    if not sf_decls:
        add("R1_HPP_STEP_FUSED_DECL_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused declaration not found")
    else:
        args = sf_decls[0]["args"]
        last = args[-1] if args else ""
        if not re.search(r"(?:const\s+std::uint8_t|std::uint8_t\s+const)\s*\*\s*d_parity\s*=\s*nullptr", last):
            add("R1_HPP_STEP_FUSED_DPARITY_DEFAULT_MISSING",
                f"step_seqs_fused last param must be `const std::uint8_t* d_parity = nullptr`; got `{last}`")

    ple8 = find_decl(hpp, "leap_q4_ple_conv_res_seqs8_dparity")
    if not ple8:
        add("R1_HPP_PLE_SEQS8_DPARITY_DECL_MISSING",
            "leap_q4_ple_conv_res_seqs8_dparity declaration not found")
    else:
        args = ple8[0]["args"]
        if len(args) < 10 or not any("d_parity" in a for a in args) or not any("stream" in a for a in args):
            add("R1_HPP_PLE_SEQS8_DPARITY_DECL_MISSING",
                f"seqs8_dparity declaration has wrong shape ({len(args)} params)")

    for legacy, rid in [
        ("leap_q4_ple_conv_res_seqs4_dparity", "R1_HPP_SEQS4_DPARITY_DECL_REMOVED"),
        ("leap_q4_gdn_raw_fp16_state_only_seqs4_dparity", "R1_HPP_STATE_ONLY_SEQS4_DPARITY_REMOVED"),
    ]:
        if not find_decl(hpp, legacy):
            add(rid, f"legacy declaration `{legacy}` must remain intact")

    # ---- gdn_leap.hip: conv_norm_gates seqs4/seqs8 dparity kernels ----
    for tag in ("seqs4", "seqs8"):
        kname = f"leap_q4_conv_norm_gates_{tag}_dparity_kernel"
        d = find_def(hip, kname)
        if d is None:
            add(f"R1_CONV_{tag.upper()}_DPARITY_KERNEL_MISSING", f"`{kname}` definition not found")
            continue
        args = d["args"]
        body = d["body"]
        if not any("d_parity" in a and "uint8_t" in a for a in args):
            add("R1_CONV_DPARITY_PARAM_MISSING", f"`{kname}` must accept const std::uint8_t* d_parity")
        if not re.search(r"d_parity\s*!=\s*nullptr", body) or not re.search(r"d_parity\s*\[\s*seq\s*\]\s*!=\s*0u?", body):
            add("R1_CONV_DPARITY_FLIP_MISSING", f"`{kname}` must flip banks from d_parity[seq]")
        suffix = tag[-1]
        for tok in (f"conv{suffix}_past", f"conv{suffix}_snap"):
            if tok not in body:
                add("R1_CONV_DPARITY_FLIP_MISSING", f"`{kname}` missing `{tok}`")
        if (not re.search(r"\bcur_past\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank1\s*:\s*bank0\s*;", body)
                or not re.search(r"\balt_past\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank0\s*:\s*bank1\s*;", body)):
            add("R1_CONV_DPARITY_BANK_FLIP_WRONG",
                f"`{kname}` cur_past/alt_past must select bank1/bank0 according to flip")
        calls = find_calls(body, "leap_q4_conv_norm_gates_seq_body")
        if not calls:
            add("R1_CONV_DPARITY_BODY_CALL_MISSING", f"`{kname}` missing body call")
            continue
        cargs = calls[0]["args"]
        if len(cargs) < 8:
            add("R1_CONV_DPARITY_BODY_CALL_MISSING", f"`{kname}` body call has too few args")
            continue
        past_arg = cargs[3].strip()
        snap_arg = cargs[4].strip()
        if "cur_past" not in past_arg:
            add("R1_CONV_DPARITY_FLIP_MISSING", f"`{kname}` past arg `{past_arg}` must be cur_past (bank-flipped)")
        ok_guard = False
        if re.search(r"rows\s*==\s*2", snap_arg) and re.search(r"!=\s*nullptr", snap_arg):
            ok_guard = True
        elif re.fullmatch(r"[A-Za-z_]\w*", snap_arg):
            m_assign = re.search(r"\b" + re.escape(snap_arg) + r"\s*=\s*([^;]+);", body)
            if m_assign:
                rhs = m_assign.group(1)
                if re.search(r"rows\s*==\s*2", rhs) and re.search(r"!=\s*nullptr", rhs):
                    ok_guard = True
        if not ok_guard:
            add("R1_CONV_DPARITY_ROWS2_GUARD_MISSING",
                f"`{kname}` must pass alt bank snap only under `rows == 2 && alt != nullptr`; got `{snap_arg}`")

    # ---- seqs8_dparity head kernel ----
    kn8 = "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel"
    d8 = find_def(hip, kn8)
    if d8 is None:
        add("R1_SEQS8_DPARITY_KERNEL_MISSING", f"`{kn8}` definition not found")
    else:
        hdr, body, args, tp = d8["header"], d8["body"], d8["args"], d8["tparams"]
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", hdr):
            add("R1_SEQS8_DPARITY_LAUNCH_BOUNDS_MISSING", "seqs8_dparity kernel must declare __launch_bounds__(512, 2)")
        if "WRITE_Q8" not in tp or "WRITE_PH128" not in tp:
            add("R1_SEQS8_DPARITY_TEMPLATE_MISSING", "seqs8_dparity kernel missing WRITE_Q8/WRITE_PH128 template params")
        mutex_pat = (
            r"static_assert\s*\(\s*(?:!\s*\(\s*WRITE_Q8\s*&&\s*WRITE_PH128\s*\)|"
            r"!\s*\(\s*WRITE_PH128\s*&&\s*WRITE_Q8\s*\)|!\s*WRITE_Q8\s*\|\|\s*!\s*WRITE_PH128|"
            r"!\s*WRITE_PH128\s*\|\|\s*!\s*WRITE_Q8)"
        )
        if not re.search(mutex_pat, body):
            add("R1_SEQS8_DPARITY_MUTEX_STATIC_ASSERT_MISSING",
                "seqs8_dparity kernel must static_assert(!(WRITE_Q8 && WRITE_PH128))")
        if not any("d_parity" in a and "uint8_t" in a for a in args):
            add("R1_SEQS8_DPARITY_PARAM_MISSING", "seqs8_dparity kernel missing d_parity param")
        if not re.search(r"d_parity\s*!=\s*nullptr", body) or not re.search(r"d_parity\s*\[\s*s\s*\]\s*!=\s*0u?", body):
            add("R1_SEQS8_DPARITY_FLIP_MISSING", "seqs8_dparity kernel must flip banks from d_parity[s]")
        for tok in ("seq8_state", "seq8_snap"):
            if tok not in body:
                add("R1_SEQS8_DPARITY_FLIP_MISSING", f"seqs8_dparity kernel missing `{tok}`")
        if (not re.search(r"\bcur_base\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank1\s*:\s*bank0\s*;", body)
                or not re.search(r"\balt_base\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank0\s*:\s*bank1\s*;", body)):
            add("R1_SEQS8_DPARITY_BANK_FLIP_WRONG",
                "seqs8_dparity kernel cur_base/alt_base must select bank1/bank0 according to flip")
        m_snaps = re.search(r"snaps\s*=\s*([^;]+);", body)
        if not m_snaps or not re.search(r"rows\s*==\s*2", m_snaps.group(1)) or not re.search(r"!=\s*nullptr", m_snaps.group(1)):
            got = m_snaps.group(1).strip() if m_snaps else "<missing>"
            add("R1_SEQS8_DPARITY_SNAPS_ROWS2_MISSING",
                f"snaps must be guarded by rows == 2 && alt_base != nullptr; got `{got}`")
        bcalls = find_calls(body, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
        if not bcalls:
            add("R1_SEQS8_DPARITY_BODY_CALL_MISMATCH",
                "seqs8_dparity kernel missing leap_q4_gdn_raw_fp16_head32_512_musa_body call")
        else:
            tmpl_norm = re.sub(r"\s+", "", bcalls[0]["tmpl"] or "")
            arg_text = bcalls[0]["args_str"]
            if (tmpl_norm != "false,WRITE_Q8,false,0,WRITE_PH128" or
                    "alt_base" not in arg_text or "snaps" not in arg_text or "total_rows" not in arg_text):
                add("R1_SEQS8_DPARITY_BODY_CALL_MISMATCH",
                    f"body call mismatch: tmpl `<{bcalls[0]['tmpl']}>`, args must pass alt_base/snaps/total_rows")
            if not (re.search(r"\bstate_h\s*=\s*cur_base\b", body) or "cur_base" in arg_text):
                add("R1_SEQS8_DPARITY_CUR_BASE_UNUSED",
                    "seqs8_dparity kernel must read/write cur_base bank, not raw bank0")

    # ---- PLE seqs8 dparity kernel + host launcher ----
    kp8 = "leap_q4_ple_conv_res_seqs8_dparity_musa_kernel"
    dp8 = find_def(hip, kp8)
    if dp8 is None:
        add("R1_PLE_SEQS8_DPARITY_KERNEL_MISSING", f"`{kp8}` definition not found")
    else:
        hdr, body, args = dp8["header"], dp8["body"], dp8["args"]
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            add("R1_PLE_SEQS8_DPARITY_LAUNCH_BOUNDS_MISSING", "ple seqs8_dparity kernel must declare __launch_bounds__(256, 4)")
        if not any("SeqBatch8" in a for a in args):
            add("R1_PLE_SEQS8_DPARITY_SEQBATCH8_MISSING", "ple seqs8_dparity kernel must take SeqBatch8")
        if not any("d_parity" in a and "uint8_t" in a for a in args):
            add("R1_PLE_SEQS8_DPARITY_PARAM_MISSING", "ple seqs8_dparity kernel missing d_parity param")
        if not re.search(r"d_parity\s*!=\s*nullptr", body) or not re.search(r"d_parity\s*\[\s*s\s*\]\s*!=\s*0u?", body):
            add("R1_PLE_SEQS8_DPARITY_FLIP_MISSING", "ple seqs8_dparity kernel must flip banks from d_parity[s]")
        for tok in ("seq8_state", "seq8_snap"):
            if tok not in body:
                add("R1_PLE_SEQS8_DPARITY_FLIP_MISSING", f"ple seqs8_dparity kernel missing `{tok}`")
        if (not re.search(r"\bcur_base\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank1\s*:\s*bank0\s*;", body)
                or not re.search(r"\balt_base\s*=\s*[^;]*\bflip\b[^;]*\?\s*bank0\s*:\s*bank1\s*;", body)):
            add("R1_PLE_SEQS8_DPARITY_BANK_FLIP_WRONG",
                "ple seqs8_dparity kernel cur_base/alt_base must select bank1/bank0 according to flip")
        if (not re.search(r"\bcur_hc\s*=\s*cur_base\s*\+", body)
                or not re.search(r"\balt_hc\s*=\s*alt_base\s*\?", body)):
            add("R1_PLE_SEQS8_DPARITY_BANK_PTR_WRONG",
                "ple seqs8_dparity kernel must index cur_hc via cur_base and alt_hc via alt_base")
        guard_ok = False
        for cond in _find_if_conditions(body):
            if (re.search(r"\bt\s*==\s*0\b", cond) and re.search(r"\brows\s*==\s*2\b", cond)
                    and re.search(r"!=\s*nullptr", cond)):
                guard_ok = True
                break
        if not guard_ok:
            add("R1_PLE_SEQS8_DPARITY_ROWS2_GUARD_MISSING",
                "ple seqs8_dparity kernel must guard snapshot write with `t == 0 && rows == 2 && alt != nullptr`")

    host8 = find_def(hip, "leap_q4_ple_conv_res_seqs8_dparity")
    if host8 is None:
        add("R1_PLE_SEQS8_HOST_LAUNCHER_MISSING", "leap_q4_ple_conv_res_seqs8_dparity host launcher not found")
    else:
        hb = host8["body"]
        if not re.search(r"seqs\.n\s*>=\s*1\s*&&\s*seqs\.n\s*<=\s*8\b", hb):
            add("R1_PLE_SEQS8_HOST_LAUNCHER_MISSING", "seqs8_dparity launcher must require 1 <= seqs.n <= 8")
        if "pack_seq_batch8" not in hb:
            add("R1_PLE_SEQS8_HOST_LAUNCHER_MISSING", "seqs8_dparity launcher must pack SeqBatch8")
        if not find_calls(hb, kp8):
            add("R1_PLE_SEQS8_HOST_LAUNCHER_MISSING", "seqs8_dparity launcher must launch seqs8_dparity kernel")

    # ---- step_seqs_fused: param, fail-closed guard, dispatch branches ----
    sf = find_def(hip, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    if sf is None:
        add("R1_STEP_FUSED_DEF_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused definition not found")
    else:
        sargs, sbody = sf["args"], sf["body"]
        if not sargs or not re.search(r"(?:const\s+std::uint8_t|std::uint8_t\s+const)\s*\*\s*d_parity\b", sargs[-1]):
            add("R1_STEP_FUSED_DPARITY_PARAM_MISSING", "step_seqs_fused must accept trailing `const std::uint8_t* d_parity`")
        guard_ok = False
        for m_req in re.finditer(r"\brequire_arg\s*\(", sbody):
            op = sbody.find("(", m_req.start())
            cl = _match_pair(sbody, op, "(", ")")
            if cl < 0:
                continue
            cargs = split_top_level(sbody[op + 1:cl])
            c0 = cargs[0] if cargs else ""
            if (re.search(r"d_parity\s*==\s*nullptr", c0) and re.search(r"split_mode\s*==\s*0", c0)
                    and re.search(r"seqs\.n\s*<=\s*8", c0)
                    and re.search(r"seqs\.n\s*==\s*1\s*&&\s*seqs\.rows\s*\[\s*0\s*\]\s*==\s*1", c0)):
                guard_ok = True
                break
        if not guard_ok:
            add("R1_STEP_FUSED_DPARITY_FAILCLOSED_MISSING",
                "step_seqs_fused must fail-closed require d_parity==nullptr || (split_mode==0 && seqs.n<=8 && !(seqs.n==1 && seqs.rows[0]==1))")
        if not re.search(r"d_parity\s*!=\s*nullptr", sbody) and not re.search(r"if\s*\(\s*d_parity\s*\)", sbody):
            add("R1_STEP_FUSED_DPARITY_BRANCH_MISSING", "step_seqs_fused missing d_parity != nullptr dispatch branch")

        c4_conv = find_calls(sbody, "leap_q4_conv_norm_gates_seqs4_dparity_kernel")
        c4_head = find_calls(sbody, "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel")
        tmpls4 = {re.sub(r"\s+", "", c["tmpl"] or "") for c in c4_head}
        req4 = {"false,false,true", "true,false,false", "false,false,false"}
        if not (c4_conv and c4_head and c4_conv[0]["pos"] < c4_head[0]["pos"] and req4.issubset(tmpls4)):
            add("R1_STEP_FUSED_SEQS4_DPARITY_DISPATCH_MISSING",
                f"seqs4 dparity dispatch missing/ordered wrong (conv={bool(c4_conv)}, head={bool(c4_head)}, tmpls={sorted(tmpls4)})")

        c8_conv = find_calls(sbody, "leap_q4_conv_norm_gates_seqs8_dparity_kernel")
        c8_head = find_calls(sbody, "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel")
        tmpls8 = {re.sub(r"\s+", "", c["tmpl"] or "") for c in c8_head}
        req8 = {"false,true", "true,false", "false,false"}
        if not (c8_conv and c8_head and c8_conv[0]["pos"] < c8_head[0]["pos"] and req8.issubset(tmpls8)):
            add("R1_STEP_FUSED_SEQS8_DPARITY_DISPATCH_MISSING",
                f"seqs8 dparity dispatch missing/ordered wrong (conv={bool(c8_conv)}, head={bool(c8_head)}, tmpls={sorted(tmpls8)})")

        for old in (
            "leap_q4_conv_norm_gates_seqs4_kernel",
            "leap_q4_conv_norm_gates_seqs8_kernel",
            "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel",
            "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
        ):
            if old not in sbody:
                add("R1_STEP_FUSED_NONDPARITY_PATH_DROPPED", f"old non-dparity kernel `{old}` removed")

    return errs


# =============================================================================
# R2 static audit: seams_qwen4.cpp
# =============================================================================

def audit_r2_static(seams_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    s = strip_comments(seams_raw)

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # ---- PLE rows_of_ dparity path ----
    m_ple = re.search(r"e\s*->\s*rows_of_\s*!=\s*nullptr\s*&&\s*b\.ple_hist\s*!=\s*nullptr", s)
    if not m_ple:
        add("R2_PLE_BLOCK_MISSING", "PLE rows_of_ dparity block not found")
    else:
        cond_win = s[max(0, m_ple.start() - 80): m_ple.end() + 200]
        if not re.search(r"n\s*>=\s*1\s*&&\s*n\s*<=\s*16\b", cond_win):
            add("R2_PLE_N16_EXTEND_MISSING", "PLE rows_of_ dparity gate must be widened to n <= 16")
        ple_end = s.find("ple_orig(e, b, n);", m_ple.start())
        ple_win = s[m_ple.start(): ple_end if ple_end > 0 else m_ple.start() + 3500]
        if not re.search(r"batch\.n\s*<\s*8\b", ple_win):
            add("R2_PLE_BATCH8_EXTEND_MISSING", "PLE loop must allow batch.n < 8")
        if not re.search(r"batch\.n\s*>=\s*1\s*&&\s*batch\.n\s*<=\s*8\b", ple_win):
            add("R2_PLE_BATCH8_EXTEND_MISSING", "PLE acceptance must allow batch.n <= 8")
        has4 = bool(find_calls(ple_win, "leap_q4_ple_conv_res_seqs4_dparity"))
        has8 = bool(find_calls(ple_win, "leap_q4_ple_conv_res_seqs8_dparity"))
        if not has4:
            add("R2_PLE_SEQS4_DISPATCH_MISSING", "PLE block must call leap_q4_ple_conv_res_seqs4_dparity")
        if not has8:
            add("R2_PLE_SEQS8_DISPATCH_MISSING", "PLE block must call leap_q4_ple_conv_res_seqs8_dparity")
        if not re.search(r"batch\.n\s*<=\s*4\b", ple_win):
            add("R2_PLE_BATCH_SPLIT_BRANCH_MISSING", "PLE block must split batch.n <= 4 vs > 4 dispatch")

    # ---- generic GDN rows_of_ raw_fp16 path ----
    calls = find_calls(s, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    target_call = None
    for c in calls:
        if "use_ph128" in c["args_str"] or "gdn_out_fp32" in c["args_str"] or "d_parity" in c["args_str"]:
            target_call = c
            break
    if target_call is None and calls:
        target_call = calls[-1]
    if target_call is None:
        add("R2_GDN_STEP_FUSED_CALL_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused call not found")
    else:
        cargs = target_call["args"]
        last_arg = cargs[-1].strip() if cargs else ""
        if not re.search(r"\bd_parity\b", last_arg):
            add("R2_GDN_STEP_FUSED_DPARITY_ARG_MISSING",
                f"step_seqs_fused trailing arg must be d_parity; got `{last_arg}`")
        win = s[max(0, target_call["pos"] - 2200): target_call["pos"]]
        if ("resolve_packed_dparity_ptr" not in win
                or not re.search(r"resolve_packed_dparity_ptr\s*\(\s*e\s*\)", win)):
            add("R2_GDN_DPARITY_GATE_MISSING",
                "generic rows_of_ path must compute d_parity via resolve_packed_dparity_ptr(e)")
        elif not re.search(r"d_parity\b", win):
            add("R2_GDN_DPARITY_GATE_MISSING", "d_parity variable definition not found before call")
        if "gdn_split_v_off" not in win:
            add("R2_GDN_DPARITY_GATE_MISSING", "d_parity gate must check gdn_split_v_off (split_mode==0)")
        if not re.search(r"conv\.n\s*>=\s*1\s*&&\s*conv\.n\s*<=\s*8\b", win):
            add("R2_GDN_DPARITY_GATE_MISSING", "d_parity gate must require conv.n >= 1 && conv.n <= 8")
        if not re.search(r"conv\.n\s*==\s*1\s*&&\s*conv\.rows\s*\[\s*0\s*\]\s*==\s*1", win):
            add("R2_GDN_DPARITY_GATE_MISSING",
                "d_parity gate must exclude single-seq single-row conv.n==1 && conv.rows[0]==1")

    # ---- HERD_MUSA_PROFILE_GDN ----
    m_cnt = re.search(r"static\s+std::atomic<int>\s+prof_gdn_cnt\s*\[\s*(\d+)\s*\]", s)
    if not m_cnt or int(m_cnt.group(1)) < 17:
        got = m_cnt.group(1) if m_cnt else "<missing>"
        add("R2_PROFILE_GDN_BOUNDS_MISSING",
            f"prof_gdn_cnt must have >= 17 entries to index n==16 safely; got {got}")
    m_pg = re.search(r"prof_gdn\s*&&", s)
    if not m_pg:
        add("R2_PROFILE_GDN_N16_MISSING", "HERD_MUSA_PROFILE_GDN guard not found")
    else:
        pg_win = s[m_pg.start(): m_pg.start() + 320]
        if not re.search(r"n\s*==\s*16\b", pg_win):
            add("R2_PROFILE_GDN_N16_MISSING", "HERD_MUSA_PROFILE_GDN must include n == 16")

    return errs


# =============================================================================
# R3 C++20 UBSan 8-slot 3-state dparity 0-ULP oracle
# =============================================================================

ORACLE_CPP = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>

static constexpr int kSlots = 8;
static constexpr int kKinds = 3;
static constexpr int kBeats = 64;
static constexpr int kLen[kKinds] = {12, 24, 16};
static constexpr int kMaxL = 24;

static uint32_t g_rng = 0x20B2026u;
static uint32_t xorshift32() {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static void init_vec(float* v, int L, int seed) {
    uint32_t s = 0x9E3779B9u ^ (uint32_t(seed) * 2654435761u);
    for (int i = 0; i < L; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        v[i] = float(int(s & 0xFFFFu) - 32768) * (1.0f / 4096.0f);
    }
}
static void apply_token(float* st, int L, int kind, int beat, int slot, int t) {
    uint32_t s = 0xC0FFEEu ^ (uint32_t(beat) * 73856093u) ^ (uint32_t(slot) * 19349663u)
                 ^ (uint32_t(kind) * 83492791u) ^ (uint32_t(t) * 2654435761u);
    for (int i = 0; i < L; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const float x = float(int(s % 2001u) - 1000) * (1.0f / 512.0f);
        st[i] = st[i] * 0.75f + x * (0.5f + 0.03125f * float(i & 7));
    }
}
static float checksum(const float* st, int L, int kind, int slot) {
    float acc = 0.0f;
    for (int i = 0; i < L; ++i) {
        acc += st[i] * (1.0f + 0.0625f * float((i + kind + slot) & 15));
    }
    return acc;
}
static float base_forward(float* st, float* snap, int L, int wlen, int kind, int beat, int slot) {
    apply_token(st, L, kind, beat, slot, 0);
    if (wlen == 2 && snap != nullptr) std::memcpy(snap, st, sizeof(float) * size_t(L));
    if (wlen == 2) apply_token(st, L, kind, beat, slot, 1);
    return checksum(st, L, kind, slot);
}
static float dpar_forward(float* bank0, float* bank1, int parity, int L, int wlen, int kind, int beat, int slot,
                          bool check_untouched_alt, bool* untouched_ok) {
    float* cur = parity ? bank1 : bank0;
    float* alt = parity ? bank0 : bank1;
    float saved[kMaxL];
    if (check_untouched_alt) std::memcpy(saved, alt, sizeof(float) * size_t(L));
    apply_token(cur, L, kind, beat, slot, 0);
    if (wlen == 2 && alt != nullptr) std::memcpy(alt, cur, sizeof(float) * size_t(L));
    if (wlen == 2) apply_token(cur, L, kind, beat, slot, 1);
    if (check_untouched_alt) {
        if (std::memcmp(saved, alt, sizeof(float) * size_t(L)) != 0) *untouched_ok = false;
    }
    return checksum(cur, L, kind, slot);
}
int main() {
    float base_st[kKinds][kSlots][kMaxL];
    float base_snap[kKinds][kSlots][kMaxL];
    float bank[kKinds][kSlots][2][kMaxL];
    int parity[kSlots] = {0};
    for (int k = 0; k < kKinds; ++k) {
        for (int s = 0; s < kSlots; ++s) {
            init_vec(base_st[k][s], kLen[k], 1000 + k * 100 + s);
            init_vec(base_snap[k][s], kLen[k], 5000 + k * 100 + s);
            init_vec(bank[k][s][0], kLen[k], 1000 + k * 100 + s);
            init_vec(bank[k][s][1], kLen[k], 7000 + k * 100 + s);
        }
    }
    int flips = 0, wlen1_p1 = 0, wlen2_p1 = 0, rejects = 0, accepts2 = 0, untouched_checked = 0;
    bool untouched_ok = true;
    const int pre_wlen[8] = {2, 1, 2, 2, 2, 1, 2, 1};
    const int pre_kept[8] = {1, 1, 2, 1, 2, 1, 2, 1};
    for (int beat = 0; beat < kBeats; ++beat) {
        for (int s = 0; s < kSlots; ++s) {
            int wlen, kept;
            if (beat < 8) {
                wlen = pre_wlen[beat];
                kept = pre_kept[beat];
            } else {
                const uint32_t r = xorshift32();
                wlen = 1 + int(r & 1u);
                kept = (wlen == 2 && ((r >> 3) & 1u)) ? 2 : 1;
            }
            const int p_before = parity[s];
            if (wlen == 1 && p_before == 1) ++wlen1_p1;
            if (wlen == 2 && p_before == 1) ++wlen2_p1;
            if (wlen == 2 && kept == 1) ++rejects;
            if (wlen == 2 && kept == 2) ++accepts2;
            const bool check_untouched = (wlen == 1 && p_before == 1);
            if (check_untouched) ++untouched_checked;
            for (int k = 0; k < kKinds; ++k) {
                const int L = kLen[k];
                const float ob = base_forward(base_st[k][s], base_snap[k][s], L, wlen, k, beat, s);
                const float od = dpar_forward(bank[k][s][0], bank[k][s][1], p_before, L, wlen, k, beat, s,
                                              check_untouched, &untouched_ok);
                if (std::memcmp(&ob, &od, sizeof(float)) != 0) {
                    std::printf("FAIL output mismatch beat=%d slot=%d kind=%d wlen=%d kept=%d ob=%.9g od=%.9g\n",
                                beat, s, k, wlen, kept, ob, od);
                    return 1;
                }
                if (wlen == 2 && kept == 1) {
                    std::memcpy(base_st[k][s], base_snap[k][s], sizeof(float) * size_t(L));
                }
            }
            if (wlen == 2 && kept == 1) {
                parity[s] ^= 1;
                ++flips;
            }
            for (int k = 0; k < kKinds; ++k) {
                const int L = kLen[k];
                const float* cur = bank[k][s][parity[s]];
                if (std::memcmp(cur, base_st[k][s], sizeof(float) * size_t(L)) != 0) {
                    std::printf("FAIL state mismatch beat=%d slot=%d kind=%d wlen=%d kept=%d parity=%d\n",
                                beat, s, k, wlen, kept, parity[s]);
                    return 1;
                }
            }
        }
    }
    if (!untouched_ok) {
        std::printf("FAIL alt bank modified during wlen==1 && parity==1\n");
        return 1;
    }
    if (flips == 0 || wlen1_p1 == 0 || wlen2_p1 == 0 || rejects == 0 || accepts2 == 0 || untouched_checked == 0) {
        std::printf("FAIL insufficient coverage flips=%d wlen1_p1=%d wlen2_p1=%d rejects=%d accepts2=%d untouched=%d\n",
                    flips, wlen1_p1, wlen2_p1, rejects, accepts2, untouched_checked);
        return 1;
    }
    for (int s = 0; s < kSlots; ++s) {
        if (parity[s]) {
            for (int k = 0; k < kKinds; ++k) {
                std::memcpy(bank[k][s][0], bank[k][s][1], sizeof(float) * size_t(kLen[k]));
            }
            parity[s] = 0;
        }
    }
    for (int k = 0; k < kKinds; ++k) {
        for (int s = 0; s < kSlots; ++s) {
            if (std::memcmp(bank[k][s][0], base_st[k][s], sizeof(float) * size_t(kLen[k])) != 0) {
                std::printf("FAIL rehome mismatch kind=%d slot=%d\n", k, s);
                return 1;
            }
        }
    }
    std::printf("X20B_ORACLE_OK beats=%d slots=%d flips=%d wlen1_p1=%d wlen2_p1=%d rejects=%d accepts2=%d untouched=%d\n",
                kBeats, kSlots, flips, wlen1_p1, wlen2_p1, rejects, accepts2, untouched_checked);
    return 0;
}
"""


def compile_and_run_cpp(src: str, tag: str) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x20b_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        return run.returncode, run.stdout, run.stderr


# =============================================================================
# R4 clean canonical fixture
# =============================================================================

FIXTURE_HPP = r"""
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    const SeqBatch& seqs, const std::uint8_t* d_parity, const float* o_norm, float* out,
    void* out_xq, int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    bool output_sigmoid, bool write_ph128 = false);

void leap_q4_ple_conv_res_seqs4_dparity(
    const float* conv_in, const float* gated, const float* w_conv, const SeqBatch& seqs,
    const std::uint8_t* d_parity, float* hidden, int channels, int conv_k, int dil, void* stream);

void leap_q4_ple_conv_res_seqs8_dparity(
    const float* conv_in, const float* gated, const float* w_conv, const SeqBatch& seqs,
    const std::uint8_t* d_parity, float* hidden, int channels, int conv_k, int dil, void* stream);

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap, float* qkv_tmp, float* alpha_tmp,
    float* beta_tmp, const float* dt, const float* a, const SeqBatch& seqs,
    const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
    float norm_eps, void* stream, bool output_sigmoid,
    void* out_q8 = nullptr, bool write_ph128 = false, const std::uint8_t* d_parity = nullptr);
"""

FIXTURE_HIP = r"""
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv4,
    const SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv4_past(conv4, seq);
    float* bank1 = conv4_snap(conv4, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq4_rows(seqs4, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq4_first(seqs4, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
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
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

template <bool WRITE_Q8 = true, bool WRITE_PH128 = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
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
    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(
        qkv, decay, share, cur_base, out, z_base, z_row_stride, o_norm, out_q8,
        h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, 0u, snaps,
        first, total_rows);
}

__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_seqs8_dparity_musa_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ hidden,
    int channels, int conv_k, int dil) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) return;
    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    float* cur_hc = cur_base + std::size_t(c) * std::size_t(hlen);
    float* alt_hc = alt_base ? (alt_base + std::size_t(c) * std::size_t(hlen)) : nullptr;
    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = cur_hc[r];
    for (int t = 0; t < rows; ++t) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = conv_in[std::size_t(first + t) * std::size_t(channels) + std::size_t(c)];
        if (t == 0 && rows == 2 && alt_hc != nullptr) {
            for (int r = 0; r < hlen; ++r) alt_hc[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) cur_hc[r] = h[r];
}

void leap_q4_ple_conv_res_seqs8_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    require_arg(seqs.n >= 1 && seqs.n <= 8 && hlen > 0 && hlen <= 16,
                "leap_q4_ple_conv_res_seqs8_dparity: requires 1 <= seqs.n <= 8 and hist_len in 1..16");
    const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
    leap_q4_ple_conv_res_seqs8_dparity_musa_kernel<<<dim3(grid_div(channels, 256), unsigned(seqs.n)), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, seqs8, d_parity, hidden, channels, conv_k, dil);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_seqs8_dparity");
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    bool output_sigmoid,
    void* out_q8,
    bool write_ph128,
    const std::uint8_t* d_parity) {
    if (rows <= 0) return;
    const int split_mode = musa_gdn_split_v_mode();
    require_arg(!write_ph128 || (out_q8 != nullptr && split_mode == 0 && seqs.n <= 8 &&
                                 !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: write_ph128 requires non-null out_q8, split_mode == 0, seqs.n <= 8");
    require_arg(d_parity == nullptr || (split_mode == 0 && seqs.n <= 8 && !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: d_parity requires split_mode==0, seqs.n<=8, non-single-row");
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
    if (use_seqs4) {
        const SeqConvBatch4 conv4 = pack_seq_conv_batch4(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            leap_q4_conv_norm_gates_seqs4_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        } else {
            leap_q4_conv_norm_gates_seqs4_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
    } else if (use_seqs8) {
        const SeqConvBatch8 conv8 = pack_seq_conv_batch8(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        } else {
            leap_q4_conv_norm_gates_seqs8_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps, 0);
    }
    if (split_mode > 0) {
    } else if (use_seqs4) {
        if (d_parity != nullptr) {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            }
        } else {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
    } else if (use_seqs8) {
        if (d_parity != nullptr) {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride,
            o_norm, out_q8, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
}
"""

FIXTURE_SEAMS = r"""
        if (e->rows_of_ != nullptr && b.ple_hist != nullptr && n >= 1 && n <= 16) {
            const std::uint8_t* const d_parity = resolve_packed_dparity_ptr(e);
            if (d_parity != nullptr) {
                herd::leapquant::SeqBatch batch;
                batch.n = 0;
                bool valid_seq_rows = true;
                int i = 0;
                for (int m; i < n && batch.n < 8; i += m) {
                    const int seq = e->rows_of_[i].seq;
                    m = (i + 1 < n && e->rows_of_[i + 1].seq == seq) ? 2 : 1;
                    if (i + m < n && e->rows_of_[i + m].seq == seq) {
                        valid_seq_rows = false;
                        break;
                    }
                    batch.first[batch.n] = i;
                    batch.rows[batch.n] = m;
                    ++batch.n;
                }
                if (valid_seq_rows && i == n && batch.n >= 1 && batch.n <= 8) {
                    if (batch.n <= 4) {
                        herd::leapquant::leap_q4_ple_conv_res_seqs4_dparity(
                            e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                            batch, d_parity, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_);
                    } else {
                        herd::leapquant::leap_q4_ple_conv_res_seqs8_dparity(
                            e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                            batch, d_parity, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_);
                    }
                    return;
                }
            }
        }
        ple_orig(e, b, n);
        return;

    static std::atomic<int> prof_gdn_cnt[17]{};
    bool do_pg = false;
    if (prof_gdn && (n == 4 || n == 8 || n == 16)) {
        do_pg = (prof_gdn_cnt[n].fetch_add(1, std::memory_order_relaxed) == 5);
    }

            if (raw_fp16) {
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
                static const bool gdn_split_v_off = true;
                const bool use_ph128 = packed_proj && gdn_split_v_off && musa_wo_perhead128_enabled();
                if (packed_proj) {
                    void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                    float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
                    const std::uint8_t* const d_parity =
                        (gdn_split_v_off && conv.n >= 1 && conv.n <= 8 &&
                         !(conv.n == 1 && conv.rows[0] == 1)) ? resolve_packed_dparity_ptr(e) : nullptr;
                    herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused(
                        e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), conv.state, conv.snap,
                        e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                        batch, strata::poly::fp(b.o_norm), gdn_out_fp32,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        cfg.output_sigmoid, gdn_out_q, use_ph128, d_parity);
                }
            }
"""


def _mut_replace(text: str, old: str, new: str, count: int = -1) -> str:
    if old not in text:
        raise RuntimeError(f"fixture replacement target not found: {old!r}")
    return text.replace(old, new, count)


def _mut_remove_ple8_decl(text: str) -> str:
    out, n = re.subn(
        r"void\s+leap_q4_ple_conv_res_seqs8_dparity\s*\([^;]*\);\s*",
        "",
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError("ple8 declaration not found in fixture hpp")
    return out


MUTANTS = [
    (
        "M01_CONV_SEQS8_ROWS2_GUARD",
        "hip",
        lambda s: _mut_replace(
            s,
            "const int rows = seq8_rows(seqs8, seq);\n"
            "    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;",
            "const int rows = seq8_rows(seqs8, seq);\n"
            "    float* snap_past = (alt_past != nullptr) ? alt_past : nullptr;",
        ),
        "R1_CONV_DPARITY_ROWS2_GUARD_MISSING",
    ),
    (
        "M02_CONV_SEQS4_ROWS2_GUARD",
        "hip",
        lambda s: _mut_replace(
            s,
            "const int rows = seq4_rows(seqs4, seq);\n"
            "    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;",
            "const int rows = seq4_rows(seqs4, seq);\n"
            "    float* snap_past = (alt_past != nullptr) ? alt_past : nullptr;",
        ),
        "R1_CONV_DPARITY_ROWS2_GUARD_MISSING",
    ),
    (
        "M03_SEQS8_DPARITY_SNAPS_ROWS2",
        "hip",
        lambda s: _mut_replace(
            s,
            "const unsigned snaps = (rows == 2 && alt_base != nullptr) ? 1u : 0u;",
            "const unsigned snaps = (alt_base != nullptr) ? 1u : 0u;",
        ),
        "R1_SEQS8_DPARITY_SNAPS_ROWS2_MISSING",
    ),
    (
        "M04_SEQS8_DPARITY_MUTEX_REMOVED",
        "hip",
        lambda s: _mut_replace(
            s,
            '    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");\n',
            "",
        ),
        "R1_SEQS8_DPARITY_MUTEX_STATIC_ASSERT_MISSING",
    ),
    (
        "M05_SEQS8_DPARITY_BODY_TEMPLATE_WRONG",
        "hip",
        lambda s: _mut_replace(
            s,
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(",
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, true, 0, WRITE_PH128>(",
        ),
        "R1_SEQS8_DPARITY_BODY_CALL_MISMATCH",
    ),
    (
        "M06_PLE_SEQS8_ROWS2_GUARD",
        "hip",
        lambda s: _mut_replace(
            s,
            "if (t == 0 && rows == 2 && alt_hc != nullptr) {",
            "if (t == 0 && alt_hc != nullptr) {",
        ),
        "R1_PLE_SEQS8_DPARITY_ROWS2_GUARD_MISSING",
    ),
    (
        "M07_STEP_FUSED_FAILCLOSED_REMOVED",
        "hip",
        lambda s: _mut_replace(
            s,
            '    require_arg(d_parity == nullptr || (split_mode == 0 && seqs.n <= 8 && !(seqs.n == 1 && seqs.rows[0] == 1)),\n'
            '                "leap_q4_gdn_raw_fp16_step_seqs_fused: d_parity requires split_mode==0, seqs.n<=8, non-single-row");\n',
            "",
        ),
        "R1_STEP_FUSED_DPARITY_FAILCLOSED_MISSING",
    ),
    (
        "M08_STEP_FUSED_SEQS4_DISPATCH_REMOVED",
        "hip",
        lambda s: _mut_replace(
            _mut_replace(
                s,
                "leap_q4_conv_norm_gates_seqs4_dparity_kernel<<<",
                "leap_q4_conv_norm_gates_seqs4_kernel<<<",
            ),
            "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<",
            "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<",
        ),
        "R1_STEP_FUSED_SEQS4_DPARITY_DISPATCH_MISSING",
    ),
    (
        "M09_STEP_FUSED_SEQS8_DISPATCH_REMOVED",
        "hip",
        lambda s: _mut_replace(
            _mut_replace(
                s,
                "leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<",
                "leap_q4_conv_norm_gates_seqs8_kernel<<<",
            ),
            "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<",
            "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<",
        ),
        "R1_STEP_FUSED_SEQS8_DPARITY_DISPATCH_MISSING",
    ),
    (
        "M10_HPP_STEP_FUSED_DEFAULT_REMOVED",
        "hpp",
        lambda s: _mut_replace(
            s,
            "bool write_ph128 = false, const std::uint8_t* d_parity = nullptr);",
            "bool write_ph128 = false, const std::uint8_t* d_parity);",
        ),
        "R1_HPP_STEP_FUSED_DPARITY_DEFAULT_MISSING",
    ),
    (
        "M11_HPP_PLE8_DECL_REMOVED",
        "hpp",
        _mut_remove_ple8_decl,
        "R1_HPP_PLE_SEQS8_DPARITY_DECL_MISSING",
    ),
    (
        "M12_SEAMS_PLE_N16_REVERTED",
        "seams",
        lambda s: _mut_replace(
            s,
            "b.ple_hist != nullptr && n >= 1 && n <= 16",
            "b.ple_hist != nullptr && n >= 1 && n <= 8",
        ),
        "R2_PLE_N16_EXTEND_MISSING",
    ),
    (
        "M13_SEAMS_PLE_SEQS8_DISPATCH_REMOVED",
        "seams",
        lambda s: _mut_replace(
            s,
            "leap_q4_ple_conv_res_seqs8_dparity",
            "leap_q4_ple_conv_res_seqs4_dparity",
        ),
        "R2_PLE_SEQS8_DISPATCH_MISSING",
    ),
    (
        "M14_SEAMS_GDN_DPARITY_ARG_REMOVED",
        "seams",
        lambda s: _mut_replace(
            s,
            "cfg.output_sigmoid, gdn_out_q, use_ph128, d_parity);",
            "cfg.output_sigmoid, gdn_out_q, use_ph128);",
        ),
        "R2_GDN_STEP_FUSED_DPARITY_ARG_MISSING",
    ),
    (
        "M15_SEAMS_GDN_DPARITY_GATE_REMOVED",
        "seams",
        lambda s: _mut_replace(
            s,
            "resolve_packed_dparity_ptr(e) : nullptr;",
            "nullptr : nullptr;",
        ),
        "R2_GDN_DPARITY_GATE_MISSING",
    ),
    (
        "M16_SEAMS_PROF_GDN_BOUNDS_REVERTED",
        "seams",
        lambda s: _mut_replace(
            s,
            "prof_gdn_cnt[17]",
            "prof_gdn_cnt[16]",
        ),
        "R2_PROFILE_GDN_BOUNDS_MISSING",
    ),
    (
        "M17_SEAMS_PROF_GDN_N16_REMOVED",
        "seams",
        lambda s: _mut_replace(
            s,
            "(n == 4 || n == 8 || n == 16)",
            "(n == 4 || n == 8)",
        ),
        "R2_PROFILE_GDN_N16_MISSING",
    ),
    (
        "M18_CONV_SEQS8_BANK_FLIP_REVERSED",
        "hip",
        lambda s: _mut_replace(
            s,
            "float* bank1 = conv8_snap(conv8, seq);\n"
            "    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;",
            "float* bank1 = conv8_snap(conv8, seq);\n"
            "    float* cur_past = (flip && bank1 != nullptr) ? bank0 : bank1;",
        ),
        "R1_CONV_DPARITY_BANK_FLIP_WRONG",
    ),
    (
        "M19_SEQS8_DPARITY_ALT_BASE_FLIP_REVERSED",
        "hip",
        lambda s: _mut_replace(
            s,
            "float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;",
            "float* alt_base = (flip && bank1 != nullptr) ? bank1 : bank0;",
        ),
        "R1_SEQS8_DPARITY_BANK_FLIP_WRONG",
    ),
]


class TestWaveX20bGdnPleSeqs8Dparity(unittest.TestCase):
    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            lines = [f"  [{rid}] {msg}" for rid, msg in errs]
            self.fail(f"{label} failed with {len(errs)} violation(s):\n" + "\n".join(lines))

    def test_r1_static_headers_and_kernels_contract(self) -> None:
        errs = audit_r1_static(GDN_HPP.read_text(), GDN_HIP.read_text())
        self._assert_no_errs(errs, "R1_SEQS8_DPARITY_HEADERS_AND_KERNELS_CONTRACT")

    def test_r2_static_seams_qwen4_wiring(self) -> None:
        errs = audit_r2_static(SEAMS_Q4.read_text())
        self._assert_no_errs(errs, "R2_SEAMS_QWEN4_PLE8_AND_GDN8_DPARITY_WIRING")

    def test_r3_cpp20_8slot_3state_dparity_0ulp_oracle(self) -> None:
        rc, out, err = compile_and_run_cpp(ORACLE_CPP, "x20b_dparity_oracle")
        self.assertIsNotNone(rc, f"oracle compile failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertEqual(rc, 0, f"oracle failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertIn("X20B_ORACLE_OK", out, f"missing oracle OK marker: {out!r} {err!r}")

    def test_r4_adversarial_19_single_fault_mutants(self) -> None:
        # 1) Canonical clean fixture must yield zero violations on both R1 and R2 audits.
        clean_r1 = audit_r1_static(FIXTURE_HPP, FIXTURE_HIP)
        self._assert_no_errs(clean_r1, "CLEAN_FIXTURE_R1")
        clean_r2 = audit_r2_static(FIXTURE_SEAMS)
        self._assert_no_errs(clean_r2, "CLEAN_FIXTURE_R2")

        killed = 0
        for name, target, mutator, expected in MUTANTS:
            with self.subTest(mutant=name):
                hpp, hip, seams = FIXTURE_HPP, FIXTURE_HIP, FIXTURE_SEAMS
                if target == "hpp":
                    hpp = mutator(hpp)
                    errs = audit_r1_static(hpp, hip)
                elif target == "hip":
                    hip = mutator(hip)
                    errs = audit_r1_static(hpp, hip)
                elif target == "seams":
                    seams = mutator(seams)
                    errs = audit_r2_static(seams)
                else:
                    self.fail(f"unknown mutant target {target}")
                rids = [rid for rid, _ in errs]
                self.assertIn(
                    expected,
                    rids,
                    f"{name} not killed by exact expected rule {expected}; observed: {errs}",
                )
                killed += 1
        self.assertEqual(killed, len(MUTANTS))


if __name__ == "__main__":
    unittest.main()
