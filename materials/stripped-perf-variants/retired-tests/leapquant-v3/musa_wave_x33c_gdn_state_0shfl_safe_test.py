#!/usr/bin/env python3
"""Wave X33-C / X33-C2 independent adversarial QA suite (pure CPU, no source edits, no GPU).

Target: `features/leapquant-v3/src/gdn_leap.hip` GDN state 0-shfl Variant A2 safety fixes:
  R1  Static hardware-safety contract audit on live `gdn_leap.hip`:
      - `raw_fp16_dot8_decay`: `asm volatile("" : "+R"(dc));` exists and lies AFTER
        `const float4 ka = k4[0];` (never before the k4/ka load);
      - `leap_q4_gdn_raw_fp16_head32_512_musa_body`: all 16 `asm volatile("" : "+R"(sX.Y))`
        pins retained and lie BEFORE `const float dc = dec_p[...]` and `const float sh = shr_p[...]`;
      - first `s0 = raw_fp16_update8_dotq(...)` is wrapped by runtime-true CTA-uniform
        `if (v_heads > 0) { ... }` (splits bb.157 to eliminate same-BB double BARRIER_LM /
        invalid `1,3,0,0` encoding, while retaining every barrier);
      - `if constexpr (ZERO_SHFL)` o+RMSNorm block starts with the WAR `__syncthreads()`
        and keeps all 5 convergent `__syncthreads()` with 0 `__shfl*` (non-lockstep safe);
      - `musa_gdn_seqs8_zero_shfl_enabled()` remains fail-closed default OFF.
  R2  C++20 UBSan 512-fiber non-lockstep oracle (live-extracted helpers + body):
      rows{1,2} x INLINE_L2_QK{false,true} x WRITE_PH128{false,true} x 4 edge data profiles
      (normal, negative/zero/positive, extreme decay/shr + asymmetric rows, all-zero qkv)
      under normal / reverse / g-grouped (g=0..3) FiberCTA schedules. For INLINE_L2_QK=false
      state/snap/out/q8 outputs must be strictly bitwise 0-ULP (`memcmp`); for INLINE_L2_QK=true
      states/out are bounded tolerance (<=1e-4) and PH128 q8 non-empty/scales bounded.
      Negative witness: removing the leading o-block WAR `__syncthreads()` from live source
      must be caught immediately by the same non-lockstep oracle.
  R3  >=17 single-fault mutants killed by exact expected rule IDs.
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


def get_def(src: str, name: str) -> Optional[Dict[str, object]]:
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

    # ---- fail-closed env switch ----
    env = get_def(clean, "musa_gdn_seqs8_zero_shfl_enabled")
    if env is None:
        add("R1_ENV_FN_MISSING", "musa_gdn_seqs8_zero_shfl_enabled missing")
    else:
        eb = str(env["body"])
        if not re.search(r'getenv\s*\(\s*"HERD_MUSA_GDN_SEQS8_ZERO_SHFL"\s*\)', eb):
            add("R1_ENV_VAR_MISSING", 'env fn missing std::getenv("HERD_MUSA_GDN_SEQS8_ZERO_SHFL")')
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", eb):
            add("R1_ENV_ABORT_MISSING", "env fn missing fail-closed abort()")
        if "stderr" not in eb:
            add("R1_ENV_STDERR_MISSING", "env fn missing stderr diagnostic")
        if not (re.search(r"!\s*v\b", eb) and re.search(r"'\s*0\s*'|\"0\"", eb)
                and re.search(r"return\s+false\s*;", eb)):
            add("R1_ENV_DEFAULT_FALSE_MISSING", "env fn must default false for unset/''/'0'")
        if not (re.search(r"'\s*1\s*'|\"1\"", eb) and re.search(r"return\s+true\s*;", eb)):
            add("R1_ENV_ONE_TRUE_MISSING", "env fn must return true for '1'")

    # ---- raw_fp16_dot8_decay: dc +R pin AFTER ka load ----
    dc_fn = get_def(clean, "raw_fp16_dot8_decay")
    if dc_fn is None:
        add("R1_DC_FN_MISSING", "raw_fp16_dot8_decay missing")
    else:
        db = str(dc_fn["body"])
        pin_m = re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*dc\s*\)\s*\)\s*;', db)
        ka_m = re.search(r"const\s+float4\s+ka\s*=\s*k4\s*\[\s*0\s*\]\s*;", db)
        if pin_m is None:
            add("R1_DC_PIN_MISSING", "raw_fp16_dot8_decay missing asm volatile(\"\" : \"+R\"(dc));")
        elif ka_m is None or pin_m.start() < ka_m.start():
            add("R1_DC_PIN_ORDER_BAD",
                "dc +R pin must lie AFTER `const float4 ka = k4[0];` (not before k4/ka load)")

    # ---- head32_512_musa_body ----
    body_def = get_def(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if body_def is None:
        add("R1_BODY_MISSING", "leap_q4_gdn_raw_fp16_head32_512_musa_body missing")
        return errs

    tmpl = norm_ws(str(body_def["tmpl"]))
    body = str(body_def["body"])
    if not re.search(r"bool\s+ZERO_SHFL\s*=\s*false\s*$", tmpl):
        add("R1_BODY_ZERO_SHFL_TEMPLATE_BAD",
            f"body template must end with `bool ZERO_SHFL = false`; got `{tmpl}`")
    if not re.search(r"__shared__\s+float\s+s_red1\s*\[\s*ZERO_SHFL\s*\?\s*kHeadDim\s*:\s*1\s*\]\s*;", body):
        add("R1_SRED1_MISSING",
            "body must declare `__shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];`")

    # ---- 16 +R state pins BEFORE dc/sh loads ----
    expected = [f"s{i}.{c}" for i in range(4) for c in "xyzw"]
    pins = [(m.group(1), m.start()) for m in re.finditer(
        r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*(s[0-3]\.[xyzw])\s*\)\s*\)\s*;', body)]
    names = [name for name, _ in pins]
    if len(names) != 16 or sorted(names) != sorted(expected):
        add("R1_PIN16_MISSING",
            f"body must retain exactly 16 state +R pins; found {len(names)}: {names}")
    else:
        dc_m = re.search(r"const\s+float\s+dc\s*=\s*dec_p\s*\[", body)
        sh_m = re.search(r"const\s+float\s+sh\s*=\s*shr_p\s*\[", body)
        if dc_m is None or sh_m is None or any(
                pos > dc_m.start() or pos > sh_m.start() for _, pos in pins):
            add("R1_PIN16_ORDER_BAD",
                "all 16 state +R pins must lie BEFORE dc/sh loads")

    # ---- ZERO_SHFL blocks ----
    zblocks = _zero_shfl_blocks(body)
    if len(zblocks) < 3:
        add("R1_ZERO_SHFL_BLOCKS_MISSING",
            f"expected >= 3 `if constexpr (ZERO_SHFL)` blocks, found {len(zblocks)}")
    for idx, (tb, _) in enumerate(zblocks):
        if "__shfl" in tb:
            add("R1_ZERO_SHFL_USES_SHFL",
                f"if constexpr (ZERO_SHFL) block #{idx} contains forbidden __shfl*")

    pred_blk = None
    o_blk = None
    inline_blk = None
    for tb, _ in zblocks:
        if (re.search(r"g\s*==\s*2\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*pred", tb)
                and re.search(r"g\s*==\s*3\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*s_red1\s*\[\s*row\s*\]\s*\+\s*pred", tb)
                and re.search(r"pred\s*=\s*s_out\s*\[\s*row\s*\]\s*\+\s*s_red1\s*\[\s*row\s*\]\s*;", tb)):
            pred_blk = tb
        if (re.search(r"g\s*==\s*2\s*\)\s*s_red1\s*\[\s*row\s*\]\s*=\s*o\s*;", tb)
                and re.search(r"o_val\s*=\s*s_out\s*\[\s*tid\s*\]\s*\+\s*s_red1\s*\[\s*tid\s*\]\s*;", tb)
                and re.search(r"s_v\s*\[\s*tid\s*\]\s*=\s*o_val\s*\*\s*o_val\s*;", tb)
                and re.search(r"s_warp\s*\[\s*8\s*\+\s*tid\s*\]", tb)):
            o_blk = tb
        if (("s_q" in tb or "s_k" in tb) and ("s_warp" in tb or "s_out" in tb)
                and "kHeadDim" in tb):
            inline_blk = tb

    if pred_blk is None:
        add("R1_PRED_REDUCTION_BAD",
            "ZERO_SHFL pred block missing exact s_out[row]+s_red1[row] SMEM summation")
    else:
        if len(re.findall(r"__syncthreads\s*\(\s*\)", pred_blk)) < 2:
            add("R1_PRED_REDUCTION_BAD",
                "ZERO_SHFL pred block must retain two convergent __syncthreads() barriers")
        if not re.search(r"pred\s*=\s*s_out\s*\[\s*row\s*\]\s*\+\s*s_red1\s*\[\s*row\s*\]\s*;", pred_blk):
            add("R1_PRED_REDUCTION_BAD",
                "ZERO_SHFL pred block missing `pred = s_out[row] + s_red1[row];`")

    if o_blk is None:
        add("R1_O_RMS_BLOCK_BAD",
            "ZERO_SHFL o+RMSNorm block missing s_out[tid]+s_red1[tid] / s_v / s_warp[8+tid]")
    else:
        leading = bool(re.match(r"^\s*__syncthreads\s*\(\s*\)\s*;", o_blk))
        n_bar = len(re.findall(r"__syncthreads\s*\(\s*\)", o_blk))
        if not leading:
            add("R1_O_WAR_BARRIER_MISSING",
                "ZERO_SHFL o block must start with leading WAR __syncthreads() before g==0 write")
        elif n_bar < 5:
            add("R1_O_BARRIER_COUNT_BAD",
                f"ZERO_SHFL o+RMSNorm block must retain 5 __syncthreads(); found {n_bar}")
        if not (re.search(r"o_val\s*=\s*s_out\s*\[\s*tid\s*\]\s*\+\s*s_red1\s*\[\s*tid\s*\]\s*;", o_blk)
                and re.search(r"s_v\s*\[\s*tid\s*\]\s*=\s*o_val\s*\*\s*o_val\s*;", o_blk)
                and re.search(r"s_warp\s*\[\s*8\s*\+\s*tid\s*\]", o_blk)):
            add("R1_O_RMS_BLOCK_BAD",
                "ZERO_SHFL o+RMSNorm block missing s_out[tid]+s_red1[tid] / s_v / s_warp[8+tid]")

    if inline_blk is None:
        add("R1_ZERO_SHFL_BLOCKS_MISSING",
            "ZERO_SHFL INLINE_L2_QK block missing s_q/s_k/s_out/s_warp reduction")

    else_with_shfl = sum(1 for _, eb in zblocks if eb and "__shfl" in eb)
    if else_with_shfl < 3:
        add("R1_OLD_SHFL_PATH_MISSING",
            "else branches of if constexpr (ZERO_SHFL) lost old __shfl_xor_sync path")

    # ---- first s0 update guarded by runtime-true CTA-uniform `if (v_heads > 0)` ----
    o_pos = body.find("float o = 0.0f;")
    o_val_pos = body.find("float o_val = 0.0f;")
    guard_m = re.search(r"if\s*\(\s*v_heads\s*>\s*0\s*\)\s*\{", body[o_pos:]) if o_pos >= 0 else None
    if o_pos < 0 or guard_m is None:
        add("R1_UPDATE_GUARD_MISSING",
            "first s0 raw_fp16_update8_dotq must be wrapped in `if (v_heads > 0) { ... }`")
    else:
        g_open = o_pos + guard_m.end() - 1
        g_close = match_pair(body, g_open, "{", "}")
        g_txt = body[g_open + 1:g_close] if g_close > g_open else ""
        s0_total = len(re.findall(
            r"\bs0\s*=\s*raw_fp16_update8_dotq\s*\(\s*s0\s*,", body))
        if not re.search(r"\bs0\s*=\s*raw_fp16_update8_dotq\s*\(\s*s0\s*,", g_txt):
            add("R1_UPDATE_GUARD_MISSING",
                "`if (v_heads > 0)` must wrap `s0 = raw_fp16_update8_dotq(s0, ...)`")
        elif s0_total != 1:
            add("R1_UPDATE_GUARD_MISSING",
                f"expected exactly 1 s0 update call, found {s0_total}")
        elif o_val_pos >= 0 and g_close > o_val_pos:
            add("R1_UPDATE_GUARD_MISSING",
                "`if (v_heads > 0)` guard must close before `float o_val = 0.0f;`")

    # ---- dot/update/fence counts ----
    dot_calls = len(re.findall(r"\braw_fp16_dot8_decay\s*\(", body))
    upd_calls = len(re.findall(r"\braw_fp16_update8_dotq\s*\(", body))
    fences = len(re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', body))
    if dot_calls != 4 or upd_calls != 4 or fences < 6:
        add("R1_DOT_UPDATE_FENCES_MISSING",
            f"expected 4 dot + 4 update + >=6 memory fences; got dot={dot_calls} "
            f"update={upd_calls} fences={fences}")

    return errs


# =============================================================================
# R2 env fail-closed CCT harness
# =============================================================================

def extract_function_raw(src: str, name: str, *, require_global: bool = False) -> Optional[str]:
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


def compile_and_run_cpp(src: str, tag: str, args: Tuple[str, ...] = (),
                        env: Optional[Dict[str, str]] = None) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x33c_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-pthread", "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=180,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=240, env=env)
        return run.returncode, run.stdout, run.stderr


def build_env_cct_cpp(live_src: str) -> Optional[str]:
    fn = extract_function_raw(live_src, "musa_gdn_seqs8_zero_shfl_enabled")
    if fn is None:
        return None
    return (
        "#include <cstdio>\n#include <cstdlib>\n"
        + fn
        + "\nint main() { bool b = musa_gdn_seqs8_zero_shfl_enabled(); "
          "std::printf(\"%d\\n\", b ? 1 : 0); return 0; }\n"
    )


# =============================================================================
# R2 C++20 UBSan 512-fiber non-lockstep oracle harness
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
    void run_cta(int nthreads, int sched, Fn&& body) {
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
        if (sched == 0) {
            for (int t = 0; t < nthreads; ++t) order[size_t(t)] = t;
        } else if (sched == 1) {
            for (int t = 0; t < nthreads; ++t) order[size_t(t)] = nthreads - 1 - t;
        } else {
            // g-grouped schedule: all tid%4==0 first, then %4==1, %4==2, %4==3.
            // Maximally adversarial against missing WAR barriers on s_out[row]/s_red1[row].
            int pos = 0;
            for (int g = 0; g < 4; ++g) {
                for (int t = 0; t < nthreads; ++t) {
                    if ((t & 3) == g) order[size_t(pos++)] = t;
                }
            }
            if (pos != nthreads) {
                g_active = nullptr;
                throw std::runtime_error("BAD_SCHEDULE_ORDER");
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

static uint64_t g_rng = 0x33C20261216ULL;
static float rand_f(float lo, float hi) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    double u = double(x >> 11) * (1.0 / double(1ULL << 53));
    return float(lo + u * (hi - lo));
}
static inline float sigmoid_exact(float x) { return 1.0f / (1.0f + std::exp(-x)); }
'''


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
        if "ZERO_SHFL" not in body:
            errs.append("R3_BODY_ZERO_SHFL_NOT_IMPLEMENTED")
        tm = re.search(r"template\s*<([^>]*)>", body)
        if not tm or tm.group(1).count(",") < 5:
            errs.append("R3_BODY_TEMPLATE_ARITY_LT6")
    # Verify the Variant A2 v_heads guard is present in the extracted body.
    if body is not None and not re.search(r"if\s*\(\s*v_heads\s*>\s*0\s*\)\s*\{", body):
        errs.append("R3_BODY_VHEADS_GUARD_MISSING")
    if errs:
        return None, errs

    code = "\n\n".join(chunks)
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

static float max_abs_diff(const float* x, const float* y, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) return std::numeric_limits<float>::quiet_NaN();
        float d = std::fabs(x[i] - y[i]);
        if (d > mx) mx = d;
    }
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
                            int rows, unsigned snaps, bool output_sigmoid,
                            StateBuffers& buf) {
    float* state_h = buf.state.data();
    float* out_p = PH128 ? nullptr : buf.out.data();
    void* q8_p = PH128 ? static_cast<void*>(buf.q8.data()) : nullptr;
    float* snap_base = (snaps != 0u) ? buf.snap.data() : nullptr;
    herd::leapquant::leap_q4_gdn_raw_fp16_head32_512_musa_body<INL, false, false, 0, PH128, Z>(
        qkv.data(), dec.data(), shr.data(), state_h, out_p,
        z.data(), 128u, onorm.data(), q8_p,
        0, 1, 1, rows, 1e-6f, output_sigmoid, snap_base, 0u, snaps, 0, rows);
}

static void fill_inputs(int profile, int rows, int row_n,
                        std::vector<float>& qkv,
                        std::vector<float>& dec,
                        std::vector<float>& shr,
                        std::vector<float>& z,
                        std::vector<float>& onorm) {
    qkv.assign(size_t(rows) * size_t(row_n), 0.0f);
    dec.assign(size_t(rows), 0.5f);
    shr.assign(size_t(rows), 0.2f);
    z.assign(size_t(rows) * 128u, 0.0f);
    onorm.assign(128u, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < row_n; ++i) {
            float v = 0.0f;
            if (profile == 0) {
                v = rand_f(-0.8f, 0.8f);
            } else if (profile == 1) {
                v = ((i + r * 7) % 4 == 0) ? -rand_f(0.15f, 2.0f)
                  : (((i + r * 5) % 11 == 0) ? 0.0f : rand_f(0.15f, 2.0f));
            } else if (profile == 2) {
                float scale = (r == 0) ? 0.01f : 4.0f;
                v = rand_f(-1.0f, 1.0f) * scale;
            } else {
                v = 0.0f;
            }
            qkv[size_t(r) * size_t(row_n) + size_t(i)] = v;
        }
        if (profile == 0) {
            dec[size_t(r)] = rand_f(0.2f, 0.9f);
            shr[size_t(r)] = rand_f(0.05f, 0.4f);
        } else if (profile == 1) {
            dec[size_t(r)] = rand_f(0.75f, 0.95f);
            shr[size_t(r)] = rand_f(0.15f, 0.4f);
        } else if (profile == 2) {
            dec[size_t(r)] = (r == 0) ? 1e-5f : 0.9999f;
            shr[size_t(r)] = (r == 0) ? 2.0f : 1e-4f;
        } else {
            dec[size_t(r)] = (r == 0) ? 1.0f : 1e-5f;
            shr[size_t(r)] = (r == 0) ? 0.0f : 2.0f;
        }
        for (int i = 0; i < 128; ++i) {
            if (profile == 0) z[size_t(r) * 128u + size_t(i)] = rand_f(-1.0f, 1.0f);
            else if (profile == 1) z[size_t(r) * 128u + size_t(i)] = (i & 1) ? 1.3f : -1.1f;
            else if (profile == 2) z[size_t(r) * 128u + size_t(i)] = rand_f(-2.0f, 2.0f);
            else z[size_t(r) * 128u + size_t(i)] = (i % 3 == 0) ? 0.0f : ((i & 1) ? 0.7f : -0.7f);
        }
    }
    for (int i = 0; i < 128; ++i) onorm[size_t(i)] = rand_f(0.5f, 1.5f);
}

template <bool INL, bool PH128>
static void run_pair_case(int rows, unsigned snaps, int profile, int sched,
                          FiberCTA& cta, bool require_bitwise, float out_tol) {
    // Deterministic per-case inputs (row_n = (2*k_heads + v_heads) * 128 = 384).
    const int row_n = 384;
    const bool output_sigmoid = ((profile & 1) == 0);
    std::vector<float> qkv, dec, shr, z, onorm;
    fill_inputs(profile, rows, row_n, qkv, dec, shr, z, onorm);

    std::vector<float> init_state(kRawFp16HeadFloats, 0.0f);
    std::vector<float> init_snap(kRawFp16HeadFloats, 0.0f);
    auto* hs = reinterpret_cast<uint16_t*>(init_state.data());
    auto* hn = reinterpret_cast<uint16_t*>(init_snap.data());
    for (size_t i = 0; i < kRawFp16HeadFloats * 2u; ++i) {
        float lo = (profile == 2) ? -1.0f : ((profile == 3) ? -0.25f : -0.5f);
        float hi = (profile == 2) ? 1.0f : ((profile == 3) ? 0.25f : 0.5f);
        hs[i] = float_to_half_bits(rand_f(lo, hi));
        hn[i] = float_to_half_bits(rand_f(-0.25f, 0.25f));
    }

    StateBuffers t, f;
    t.state = init_state; t.snap = init_snap;
    f.state = init_state; f.snap = init_snap;
    t.out.assign(size_t(rows) * 128u, -123.0f);
    f.out.assign(size_t(rows) * 128u, -123.0f);
    t.q8.assign(8192, 0.0f);
    f.q8.assign(8192, 0.0f);

    cta.run_cta(512, sched, [&]() {
        exec_state_body<true, INL, PH128>(qkv, dec, shr, z, onorm, rows, snaps, output_sigmoid, t);
    });
    cta.run_cta(512, sched, [&]() {
        exec_state_body<false, INL, PH128>(qkv, dec, shr, z, onorm, rows, snaps, output_sigmoid, f);
    });

    const size_t state_b = t.state.size() * sizeof(float);
    if (require_bitwise) {
        if (std::memcmp(t.state.data(), f.state.data(), state_b) != 0)
            fail_state("state_not_bitwise_0ulp", rows, int(snaps), profile);
        if (snaps != 0u && std::memcmp(t.snap.data(), f.snap.data(), state_b) != 0)
            fail_state("snap_not_bitwise_0ulp", rows, int(snaps), profile);
    } else {
        float st_mx = max_abs_diff(t.state.data(), f.state.data(), t.state.size());
        if (!(st_mx <= 1e-4f)) fail_state("state_diff_exceeds_tol", rows, int(snaps), profile);
        if (snaps != 0u) {
            float sn_mx = max_abs_diff(t.snap.data(), f.snap.data(), t.snap.size());
            if (!(sn_mx <= 1e-4f)) fail_state("snap_diff_exceeds_tol", rows, int(snaps), profile);
        }
    }

    if (!PH128) {
        const size_t out_b = t.out.size() * sizeof(float);
        if (require_bitwise) {
            if (std::memcmp(t.out.data(), f.out.data(), out_b) != 0)
                fail_state("out_not_bitwise_0ulp", rows, int(snaps), profile);
        } else {
            float out_mx = max_abs_diff(t.out.data(), f.out.data(), t.out.size());
            if (!(out_mx <= out_tol)) fail_state("out_diff_exceeds_tol", rows, int(snaps), profile);
        }
    } else {
        const size_t q8_b = t.q8.size() * sizeof(float);
        if (require_bitwise) {
            if (std::memcmp(t.q8.data(), f.q8.data(), q8_b) != 0)
                fail_state("ph128_not_bitwise_0ulp", rows, int(snaps), profile);
        } else {
            bool any_nonzero = false;
            for (float v : t.q8) if (v != 0.0f) any_nonzero = true;
            if (!any_nonzero) fail_state("ph128_output_not_written", rows, int(snaps), profile);
            // PH128 q8 layout for v_heads=1, d_inner=128:
            // codes: ph_tot*128 bytes; scales: ph_tot*128 bytes (1 float per row slot);
            // bias: ph_tot*(128 + 4) bytes (1 int32 per row slot).
            const size_t sc_off_f = (size_t(rows) * 128u) / 4u;
            for (int r = 0; r < rows; ++r) {
                const size_t idx = sc_off_f + size_t(r);
                if (idx < t.q8.size() && idx < f.q8.size()) {
                    float st = t.q8[idx], sf = f.q8[idx];
                    if (!(std::fabs(st - sf) <= 2e-4f))
                        fail_state("ph128_scale_diff", rows, int(snaps), profile);
                }
            }
        }
    }
}

static void run_state_matrix(FiberCTA& cta) {
    for (int profile = 0; profile < 4; ++profile) {
        for (int rows : {1, 2}) {
            for (int sched : {0, 1}) {
                // Seed deterministic input RNG per (profile, rows, sched, combo).
                g_rng = 0x33C20261216ULL ^ (uint64_t(profile) << 40)
                        ^ (uint64_t(rows) << 32) ^ (uint64_t(sched) << 24);
                run_pair_case<false, false>(rows, 0u, profile, sched, cta, true, 1e-6f);
                g_rng = 0x33C20261216ULL ^ (uint64_t(profile) << 40)
                        ^ (uint64_t(rows) << 32) ^ (uint64_t(sched) << 24) ^ 0x111ULL;
                run_pair_case<false, true>(rows, 0u, profile, sched, cta, true, 1e-6f);
                g_rng = 0x33C20261216ULL ^ (uint64_t(profile) << 40)
                        ^ (uint64_t(rows) << 32) ^ (uint64_t(sched) << 24) ^ 0x222ULL;
                run_pair_case<true, false>(rows, 0u, profile, sched, cta, false, 1e-4f);
                g_rng = 0x33C20261216ULL ^ (uint64_t(profile) << 40)
                        ^ (uint64_t(rows) << 32) ^ (uint64_t(sched) << 24) ^ 0x333ULL;
                run_pair_case<true, true>(rows, 0u, profile, sched, cta, false, 1e-4f);
            }
        }
    }
    // g-grouped adversarial schedule on key zero-shfl strict bitwise path (rows=2)
    g_rng = 0x33C20261216ULL ^ 0x444ULL;
    run_pair_case<false, false>(2, 0u, 0, 2, cta, true, 1e-6f);
    g_rng = 0x33C20261216ULL ^ 0x555ULL;
    run_pair_case<false, true>(2, 0u, 1, 2, cta, true, 1e-6f);
    g_rng = 0x33C20261216ULL ^ 0x666ULL;
    run_pair_case<true, false>(2, 0u, 2, 2, cta, false, 1e-4f);
    g_rng = 0x33C20261216ULL ^ 0x777ULL;
    run_pair_case<true, true>(2, 0u, 3, 2, cta, false, 1e-4f);
    // snaps=1 bitwise 0-ULP check
    g_rng = 0x33C20261216ULL ^ 0x888ULL;
    run_pair_case<false, false>(2, 1u, 0, 0, cta, true, 1e-6f);
}

int main(int argc, char** argv) {
    FiberCTA cta;
    if (argc > 1 && std::strcmp(argv[1], "single") == 0) {
        // Single strict-bitwise case used by the negative witness (missing WAR barrier).
        g_rng = 0x33C20261216ULL ^ 0x444ULL;
        run_pair_case<false, false>(2, 0u, 0, 2, cta, true, 1e-6f);
        if (g_state_failed) {
            std::printf("SINGLE_CASE_DIFF_DETECTED\n");
            return 1;
        }
        std::printf("SINGLE_CASE_OK\n");
        return 0;
    }
    run_state_matrix(cta);
    if (g_state_failed) return 1;
    std::printf("R3_STATE_ORACLE_OK\n");
    return 0;
}
'''
    return cpp, []


def remove_o_war_barrier(live_src: str) -> str:
    clean = strip_comments(live_src)
    d = get_def(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if d is None:
        raise AssertionError("negative witness: body missing")
    pos = int(d["pos"])
    full = str(d["full"])
    o_pos = full.find("float o_val = 0.0f;")
    if o_pos < 0:
        raise AssertionError("negative witness: o_val anchor missing")
    zpos = full.find("if constexpr (ZERO_SHFL)", o_pos)
    if zpos < 0:
        raise AssertionError("negative witness: ZERO_SHFL o block missing")
    sync = full.find("__syncthreads();", zpos)
    if sync < 0:
        raise AssertionError("negative witness: leading WAR sync missing")
    new_full = full[:sync] + "/*removed_war*/" + full[sync + len("__syncthreads();"):]
    return clean[:pos] + new_full + clean[pos + len(full):]


# =============================================================================
# R3 mutant helpers
# =============================================================================

def rep_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f"anchor not unique (count={text.count(old)}): {old[:80]!r}")
    return text.replace(old, new, 1)


def replace_in_def(clean_src: str, fname: str, fn) -> str:
    d = get_def(clean_src, fname)
    if d is None:
        raise AssertionError(f"definition missing: {fname}")
    pos = int(d["pos"])
    full = str(d["full"])
    new_full = fn(full)
    if new_full == full:
        raise AssertionError(f"mutant did not change function: {fname}")
    return clean_src[:pos] + new_full + clean_src[pos + len(full):]


def build_mutants(clean_src: str) -> List[Tuple[str, str, str]]:
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, mutated: str, expected: str) -> None:
        if mutated == clean_src:
            raise AssertionError(f"mutant {name} unchanged")
        muts.append((name, mutated, expected))

    # 1. dc +R pin moved before ka load
    def m01(f: str) -> str:
        old = (
            "    const float4 ka = k4[0];\n"
            "#if defined(__MUSA_ARCH__)\n"
            "    asm volatile(\"\" : \"+R\"(dc));\n"
            "#endif\n"
        )
        new = (
            "#if defined(__MUSA_ARCH__)\n"
            "    asm volatile(\"\" : \"+R\"(dc));\n"
            "#endif\n"
            "    const float4 ka = k4[0];\n"
        )
        return rep_once(f, old, new)
    add("M01_DC_PIN_BEFORE_KA", replace_in_def(clean_src, "raw_fp16_dot8_decay", m01),
        "R1_DC_PIN_ORDER_BAD")

    # 2. dc +R pin removed
    add("M02_DC_PIN_MISSING",
        replace_in_def(clean_src, "raw_fp16_dot8_decay",
                       lambda f: rep_once(f, "    asm volatile(\"\" : \"+R\"(dc));\n", "")),
        "R1_DC_PIN_MISSING")

    # 3. 16 state pins moved after dc/sh loads
    def m03(f: str) -> str:
        pin_first = f.find('asm volatile("" : "+R"(s0.x));')
        pin_last = f.find('asm volatile("" : "+R"(s3.w));')
        if pin_first < 0 or pin_last < 0:
            raise AssertionError("M03 pin anchor missing")
        if_start = f.rfind("#if defined(__MUSA_ARCH__)", 0, pin_first)
        if if_start < 0:
            raise AssertionError("M03 #if missing")
        endif_pos = f.find("#endif", pin_last)
        if endif_pos < 0:
            raise AssertionError("M03 #endif missing")
        endif_end = endif_pos + len("#endif")
        block = f[if_start:endif_end]
        f2 = f[:if_start] + "/*moved_pins*/" + f[endif_end:]
        sh_pos = f2.find("const float sh = shr_p[")
        if sh_pos < 0:
            raise AssertionError("M03 sh anchor missing")
        line_end = f2.find("\n", sh_pos)
        if line_end < 0:
            raise AssertionError("M03 sh newline missing")
        line_end += 1
        return f2[:line_end] + block + "\n" + f2[line_end:]
    add("M03_PIN16_AFTER_DCSH",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m03),
        "R1_PIN16_ORDER_BAD")

    # 4. one state pin removed (s3.w)
    add("M04_PIN16_ONE_DELETED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body",
                       lambda f: rep_once(f, 'asm volatile("" : "+R"(s3.w));', "")),
        "R1_PIN16_MISSING")

    # 5. remove `if (v_heads > 0)` update guard
    def m05(f: str) -> str:
        old = (
            "        if (v_heads > 0) {\n"
            "            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);\n"
            "        }\n"
        )
        new = "        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);\n"
        if old in f:
            return rep_once(f, old, new)
        m = re.search(
            r"if\s*\(\s*v_heads\s*>\s*0\s*\)\s*\{\s*(s0\s*=\s*raw_fp16_update8_dotq\s*\([^;]*\);)\s*\}",
            f, re.S)
        if not m:
            raise AssertionError("M05 guard anchor missing")
        return f[:m.start()] + m.group(1) + f[m.end():]
    add("M05_UPDATE_GUARD_REMOVED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m05),
        "R1_UPDATE_GUARD_MISSING")

    # 6. remove leading o-block WAR __syncthreads()
    def m06(f: str) -> str:
        o_pos = f.find("float o_val = 0.0f;")
        zpos = f.find("if constexpr (ZERO_SHFL)", o_pos)
        sync = f.find("__syncthreads();", zpos)
        if o_pos < 0 or zpos < 0 or sync < 0:
            raise AssertionError("M06 anchor missing")
        return f[:sync] + "/*m06_no_war*/" + f[sync + len("__syncthreads();"):]
    add("M06_O_WAR_BARRIER_REMOVED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m06),
        "R1_O_WAR_BARRIER_MISSING")

    # 7. remove middle o-block barrier (after g==1/3 add)
    def m07(f: str) -> str:
        o_pos = f.find("float o_val = 0.0f;")
        anchor = "else if (g == 3) s_red1[row] = s_red1[row] + o;"
        p = f.find(anchor, o_pos)
        if p < 0:
            raise AssertionError("M07 anchor missing")
        sync = f.find("__syncthreads();", p + len(anchor))
        if sync < 0:
            raise AssertionError("M07 sync missing")
        return f[:sync] + "/*m07_no_mid_bar*/" + f[sync + len("__syncthreads();"):]
    add("M07_O_MID_BARRIER_REMOVED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m07),
        "R1_O_BARRIER_COUNT_BAD")

    # 8. inject __shfl_xor_sync into ZERO_SHFL o block (after leading barrier)
    def m08(f: str) -> str:
        o_pos = f.find("float o_val = 0.0f;")
        zpos = f.find("if constexpr (ZERO_SHFL)", o_pos)
        sync = f.find("__syncthreads();", zpos)
        if sync < 0:
            raise AssertionError("M08 anchor missing")
        ins = "\n            (void)__shfl_xor_sync(0xffffffffu, 1.0f, 1);"
        return f[:sync + len("__syncthreads();")] + ins + f[sync + len("__syncthreads();"):]
    add("M08_SHFL_INJECTED_INTO_ZERO_SHFL",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m08),
        "R1_ZERO_SHFL_USES_SHFL")

    # 9. remove s_red1 declaration
    add("M09_SRED1_DECL_REMOVED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body",
                       lambda f: rep_once(f, "__shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];",
                                          "/*m09_no_sred1*/")),
        "R1_SRED1_MISSING")

    # 10. env default false -> true
    def m10(f: str) -> str:
        if f.count("return false;") != 1:
            raise AssertionError("M10 anchor count bad")
        return f.replace("return false;", "return true;")
    add("M10_ENV_DEFAULT_TRUE",
        replace_in_def(clean_src, "musa_gdn_seqs8_zero_shfl_enabled", m10),
        "R1_ENV_DEFAULT_FALSE_MISSING")

    # 11. env abort removed
    add("M11_ENV_NO_ABORT",
        replace_in_def(clean_src, "musa_gdn_seqs8_zero_shfl_enabled",
                       lambda f: rep_once(f, "std::abort();", "return false;")),
        "R1_ENV_ABORT_MISSING")

    # 12. env stderr -> stdout
    add("M12_ENV_NO_STDERR",
        replace_in_def(clean_src, "musa_gdn_seqs8_zero_shfl_enabled",
                       lambda f: rep_once(f, "std::fprintf(stderr,", "std::fprintf(stdout,")),
        "R1_ENV_STDERR_MISSING")

    # 13. env wrong variable name
    add("M13_ENV_WRONG_VAR",
        replace_in_def(clean_src, "musa_gdn_seqs8_zero_shfl_enabled",
                       lambda f: rep_once(f, '"HERD_MUSA_GDN_SEQS8_ZERO_SHFL"', '"HERD_WRONG_ENV"')),
        "R1_ENV_VAR_MISSING")

    # 14. pred sum corrupted + -> -
    add("M14_PRED_SUM_BROKEN",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body",
                       lambda f: rep_once(f, "pred = s_out[row] + s_red1[row];",
                                          "pred = s_out[row] - s_red1[row];")),
        "R1_PRED_REDUCTION_BAD")

    # 15. drop one update call (s3)
    def m15(f: str) -> str:
        m = re.search(r"\s*s3\s*=\s*raw_fp16_update8_dotq\s*\([^;]*\);\s*", f)
        if not m:
            raise AssertionError("M15 anchor missing")
        return f[:m.start()] + "\n" + f[m.end():]
    add("M15_UPDATE_CALL_DROPPED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m15),
        "R1_DOT_UPDATE_FENCES_MISSING")

    # 16. drop pred block first barrier
    def m16(f: str) -> str:
        anchor = "else if (g == 2) s_red1[row] = pred;"
        p = f.find(anchor)
        if p < 0:
            raise AssertionError("M16 anchor missing")
        sync = f.find("__syncthreads();", p + len(anchor))
        if sync < 0:
            raise AssertionError("M16 sync missing")
        return f[:sync] + "/*m16_no_pred_bar*/" + f[sync + len("__syncthreads();"):]
    add("M16_PRED_BARRIER_REMOVED",
        replace_in_def(clean_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body", m16),
        "R1_PRED_REDUCTION_BAD")

    # 17. template default `= false` removed
    def m17(src: str) -> str:
        return rep_once(
            src,
            "bool WRITE_PH128 = false, bool ZERO_SHFL = false>",
            "bool WRITE_PH128 = false, bool ZERO_SHFL>")
    add("M17_TEMPLATE_DEFAULT_REMOVED", m17(clean_src),
        "R1_BODY_ZERO_SHFL_TEMPLATE_BAD")

    return muts


# =============================================================================
# Tests
# =============================================================================

class WaveX33CGdnState0ShflSafeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live = GDN_HIP.read_text()
        cls.clean = strip_comments(cls.live)

    # ------------------------------------------------------------------
    # R1 static contract
    # ------------------------------------------------------------------
    def test_r1_live_static_safety_contract(self) -> None:
        errs = audit_r1(self.live)
        if errs:
            detail = "\n".join(f"  - [{rid}] {msg}" for rid, msg in errs)
            self.fail(f"R1 live static safety contract violations ({len(errs)}):\n{detail}")

    # ------------------------------------------------------------------
    # R1b fail-closed env CCT
    # ------------------------------------------------------------------
    def test_r1b_env_fail_closed_cct(self) -> None:
        cpp = build_env_cct_cpp(self.live)
        self.assertIsNotNone(cpp, "failed to extract musa_gdn_seqs8_zero_shfl_enabled")
        with tempfile.TemporaryDirectory(prefix="herd_x33c_env_") as td:
            d = Path(td)
            cpp_path = d / "env_probe.cpp"
            exe = d / "env_probe"
            cpp_path.write_text(cpp)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-o", str(exe), str(cpp_path)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, f"env probe compile failed:\n{comp.stderr}")
            base_env = {k: v for k, v in os.environ.items()
                        if k != "HERD_MUSA_GDN_SEQS8_ZERO_SHFL"}
            cases: List[Tuple[Optional[str], bool, Optional[str]]] = [
                (None, False, "0"),
                ("", False, "0"),
                ("0", False, "0"),
                ("1", False, "1"),
                ("2", True, None),
                ("true", True, None),
                (" 1", True, None),
                ("10", True, None),
                ("-1", True, None),
                ("0 ", True, None),
            ]
            for val, expect_abort, expect_out in cases:
                with self.subTest(val=val):
                    env = dict(base_env)
                    if val is not None:
                        env["HERD_MUSA_GDN_SEQS8_ZERO_SHFL"] = val
                    r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
                    if expect_abort:
                        self.assertEqual(r.returncode, -signal.SIGABRT,
                                         f"val={val!r} must SIGABRT, got rc={r.returncode} "
                                         f"out={r.stdout!r} err={r.stderr!r}")
                        self.assertIn("HERD_MUSA_GDN_SEQS8_ZERO_SHFL", r.stderr)
                    else:
                        self.assertEqual(r.returncode, 0,
                                         f"val={val!r} failed: {r.stderr}")
                        self.assertEqual(r.stdout.strip(), expect_out)

    # ------------------------------------------------------------------
    # R2 non-lockstep FiberCTA 0-ULP oracle + WAR negative witness
    # ------------------------------------------------------------------
    def test_r2_fiber_0ulp_oracle_and_war_negative_witness(self) -> None:
        cpp, errs = build_state_oracle_cpp(self.live)
        self.assertFalse(errs, f"oracle extract failed: {errs}")
        self.assertIsNotNone(cpp)
        rc, out, err = compile_and_run_cpp(cpp, "x33c_oracle")
        self.assertIsNotNone(rc, f"oracle compile failed:\n{err}\n{out}")
        self.assertEqual(rc, 0, f"live oracle FAILED (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertIn("R3_STATE_ORACLE_OK", out)

        # Negative witness: delete the o-block leading WAR __syncthreads() in live source;
        # the same non-lockstep single-case oracle must detect the race (nonzero rc).
        try:
            mutated = remove_o_war_barrier(self.live)
        except AssertionError as e:
            self.fail(f"negative witness mutation failed: {e}")
        # Also verify static audit flags the missing WAR barrier.
        ids = {rid for rid, _ in audit_r1(mutated)}
        self.assertIn("R1_O_WAR_BARRIER_MISSING", ids,
                      f"R1 audit failed to catch removed WAR barrier; ids={sorted(ids)}")
        cpp_m, errs_m = build_state_oracle_cpp(mutated)
        self.assertFalse(errs_m, f"mutated oracle extract failed: {errs_m}")
        self.assertIsNotNone(cpp_m)
        rc_m, out_m, err_m = compile_and_run_cpp(cpp_m, "x33c_oracle_no_war", args=("single",))
        self.assertIsNotNone(rc_m, f"mutated oracle compile failed:\n{err_m}\n{out_m}")
        self.assertNotEqual(rc_m, 0,
                            f"negative witness FAILED: removing o WAR barrier was NOT caught by "
                            f"non-lockstep oracle; rc={rc_m} out={out_m!r} err={err_m!r}")
        self.assertIn("R3_STATE_FAIL", err_m,
                      f"negative witness failed with wrong failure mode: err={err_m!r}")

    # ------------------------------------------------------------------
    # R3 mutants killed by exact expected rule id
    # ------------------------------------------------------------------
    def test_r3_adversarial_single_fault_mutants(self) -> None:
        muts = build_mutants(self.clean)
        self.assertGreaterEqual(len(muts), 12, f"need >=12 mutants, built {len(muts)}")
        survivors: List[str] = []
        for name, mutated, expected in muts:
            got_ids = [rid for rid, _ in audit_r1(mutated)]
            if expected not in got_ids:
                survivors.append(f"{name}: expected {expected}, got {got_ids}")
        if survivors:
            self.fail("Surviving/incorrectly-killed mutants:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
