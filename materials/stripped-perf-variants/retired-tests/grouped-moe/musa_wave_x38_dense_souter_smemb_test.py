#!/usr/bin/env python3
"""Wave X38-2 independent adversarial QA: U4 & U8 dense souter SMEM-B coalesced activation kernels.

Covers:
  R1 Static & resource contract audit:
     - original souter_decode_n8 kernels and fallback dispatch preserved;
     - U4/U8 souter_smemb kernels: template/static_assert/launch_bounds/SMEM <=2048B/
       0-shfl/0-atomic/XOR swizzle/safe row clamp/0x80808080 padding/unconditional wc=wn/
       exact epilogue terms;
     - fail-closed env switches: HERD_MUSA_U4_DENSE_SOUTER_SMEMB default OFF (live S80
       mp_21 falsified accuracy & speed) and HERD_MUSA_U8_DENSE_SOUTER_SMEMB default ON;
     - host dispatchers gate on rows/16B alignment/n_in divisibility and dispatch smemb
       BEFORE original souter, preserving FIXED_FULL branches and U8 2x32 recursion.
  R2 Fail-closed env CCT subprocess (adversarial inputs x 2 env vars + cross-env isolation).
  R3 Real C++20 UBSan 128-fiber multi-schedule (Forward/Reverse/Shuffle) 0-ULP bit-exact
     oracle comparing live original souter_decode_n8 vs new souter_smemb_decode_n8 with
     genuine __syncthreads() rendezvous + IMMA issue-count equality; plus bank-conflict
     mathematical/empirical check (0-way write/read + negative witness), mprotect(PROT_NONE)
     guard-page OOB proof, and dynamic negative witnesses (missing barrier race + bit flip).
  R4 >=20 single-fault static mutants, each killed by exact rule ID.
"""
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
U8_SRC = ROOT / "features/grouped-moe/src/imma_repack.hip"

U4_ENV = "HERD_MUSA_U4_DENSE_SOUTER_SMEMB"
U8_ENV = "HERD_MUSA_U8_DENSE_SOUTER_SMEMB"


# ============================================================================
# Comment-aware source slicing & normalization
# ============================================================================
def strip_comments(src: str) -> str:
    out = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def slice_fn(src: str, name: str):
    """Return (prefix_before_name_up_to_brace, full_fn_text, body_text) or (None, None, None)."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        return None, None, None
    brace = src.find("{", m.end())
    if brace == -1:
        return None, None, None
    depth = 0
    i = brace
    n = len(src)
    in_str = in_chr = False
    esc = False
    while i < n:
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                decl_start = src.rfind("\n", 0, m.start()) + 1
                t_start_abs = decl_start
                win_start = max(0, m.start() - 300)
                pre = src[win_start:m.start()]
                tmatches = list(re.finditer(r"\btemplate\s*<[^>]*>", pre))
                if tmatches and (m.start() - (win_start + tmatches[-1].end())) < 180:
                    t_start_abs = win_start + tmatches[-1].start()
                full = src[t_start_abs:i + 1]
                body = src[brace + 1:i]
                return src[t_start_abs:brace], full, body
        i += 1
    return None, None, None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract_template_def(src: str, name: str) -> str:
    """Extract a template<...> or plain declaration through matching closing brace."""
    _, full, _ = slice_fn(src, name)
    if full is None:
        raise AssertionError(f"missing {name}")
    return full


# ============================================================================
# R1 Static & resource contract audit
# ============================================================================
def _check_env_fn(env_full, env_name, code, add, label, default_on: bool):
    if env_full is None:
        add(code, f"{label} env switch missing")
        return
    en = norm(env_full)
    if env_name not in en:
        add(code, f"{label} env switch must read {env_name}")
    want_ret = "true" if default_on else "false"
    forbid_ret = "false" if default_on else "true"
    pat_want_exact = (
        rf"if\s*\(\s*!\s*v\s*\|\|\s*(?:v\s*\[\s*0\s*\]\s*==\s*'\\0'|!\s*\*\s*v)\s*\)\s*return\s+{want_ret}\s*;"
    )
    pat_forbid = (
        rf"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+{forbid_ret}\s*;"
    )
    if not re.search(pat_want_exact, en):
        add(code, f"{label} env switch must default {want_ret} for unset/empty")
    if re.search(pat_forbid, en):
        add(code, f"{label} env switch must not return {forbid_ret} for unset/empty")
    if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'[^;]*return\s+true\s*;", en):
        add(code, f"{label} env switch must return true for '1'")
    if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'[^;]*return\s+false\s*;", en):
        add(code, f"{label} env switch must return false for '0'")
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", en):
        add(code, f"{label} env switch must abort on invalid value")
    if "stderr" not in en or env_name not in en.split("stderr", 1)[-1]:
        add(code, f"{label} env switch stderr must name env var")


def audit_source(u4: str, u8: str):
    errs = []

    def add(code, msg):
        errs.append((code, msg))

    # ---- Original souter kernels preserved ----
    _, full_u4_orig, _ = slice_fn(u4, "imma_u4_c64_souter_decode_n8_kernel")
    if full_u4_orig is None:
        add("R1_U4_SMEMB_FALLBACK", "original imma_u4_c64_souter_decode_n8_kernel missing")
    _, full_u8_orig, _ = slice_fn(u8, "imma_u8_c64_souter_decode_n8_kernel")
    if full_u8_orig is None:
        add("R1_U8_SMEMB_FALLBACK", "original imma_u8_c64_souter_decode_n8_kernel missing")

    # ---- U4 new smemb kernel ----
    p_u4, full_u4, body_u4 = slice_fn(u4, "imma_u4_c64_souter_smemb_decode_n8_kernel")
    if full_u4 is None:
        add("R1_U4_SMEMB_KERNEL", "imma_u4_c64_souter_smemb_decode_n8_kernel missing")
    else:
        pnorm = norm(p_u4 or "")
        bnorm = norm(body_u4)
        if "template <int N8, bool FIXED_FULL>" not in pnorm:
            add("R1_U4_SMEMB_KERNEL", "U4 smemb template must be <int N8, bool FIXED_FULL>")
        header = norm(full_u4[: full_u4.find("{")]) if "{" in full_u4 else ""
        if "__launch_bounds__(128, 4)" not in header:
            add("R1_U4_SMEMB_KERNEL", "U4 smemb must have __launch_bounds__(128, 4)")
        if not re.search(r"static_assert\s*\(\s*N8\s*==\s*2\b", bnorm):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb must static_assert(N8 == 2)")
        if not re.search(r"__shared__\s+uint4\s+\w+\s*\[\s*128\s*\]", body_u4):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb must declare __shared__ uint4 s_x[128] (2048 B)")
        if "__shfl" in body_u4:
            add("R1_U4_SMEMB_KERNEL", "U4 smemb forbidden __shfl*")
        if re.search(r"\batomic\w*\s*\(", body_u4):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb forbidden atomic")
        if not (
            re.search(r"\b[A-Za-z_]\w*\s*<<\s*3\b", body_u4)
            and re.search(r"\^[^;\n]*&\s*7[uU]?\b", body_u4)
            and re.search(r"<<\s*3\s*\)\s*\|", body_u4)
        ):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb must use XOR swizzle (bx_r << 3) | (bx_q ^ (bx_r & 7))")
        if not re.search(r"\b[A-Za-z_]\w*safe\w*\b", body_u4):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing safe row clamp (bx_r_safe)")
        if "0x80808080" not in body_u4.lower():
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing 0x80808080 lane fill")
        if not re.search(r"\b(?:wc|w_cur|wcur|w0)\s*=\s*(?:wn|w_next|wnext|w1)\s*;", body_u4):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing unconditional wc = wn PHI merge")
        if not re.search(r"uint32_t\s*\(\s*n_in\s*\)\s*<<\s*10\b", bnorm):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing bias_k = uint32_t(n_in) << 10")
        if not re.search(r"\(\s*wsu\s*<<\s*7\s*\)", bnorm):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing (wsu << 7) epilogue term")
        if not re.search(r"\(\s*x_sums\s*\[\s*col_safe\s*\]\s*<<\s*3\s*\)", bnorm):
            add("R1_U4_SMEMB_KERNEL", "U4 smemb missing (x_sums[col_safe] << 3) epilogue term")

    # ---- U8 new smemb kernel ----
    p_u8, full_u8, body_u8 = slice_fn(u8, "imma_u8_c64_souter_smemb_decode_n8_kernel")
    if full_u8 is None:
        add("R1_U8_SMEMB_KERNEL", "imma_u8_c64_souter_smemb_decode_n8_kernel missing")
    else:
        pnorm = norm(p_u8 or "")
        bnorm = norm(body_u8)
        if "template <int N8, bool FIXED_FULL>" not in pnorm:
            add("R1_U8_SMEMB_KERNEL", "U8 smemb template must be <int N8, bool FIXED_FULL>")
        header = norm(full_u8[: full_u8.find("{")]) if "{" in full_u8 else ""
        if "__launch_bounds__(128, 4)" not in header:
            add("R1_U8_SMEMB_KERNEL", "U8 smemb must have __launch_bounds__(128, 4)")
        if not re.search(r"static_assert\s*\(\s*N8\s*>=\s*2\s*&&\s*N8\s*<=\s*4\b", bnorm):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb must static_assert(N8 >= 2 && N8 <= 4)")
        m_sh = re.search(r"__shared__\s+uint4\s+(\w+)\s*\[\s*([^\]]+)\]", body_u8)
        if not m_sh:
            add("R1_U8_SMEMB_KERNEL", "U8 smemb must declare __shared__ uint4 s_x[...] <= 2048 B")
        else:
            expr = norm(m_sh.group(2))
            has_kTile = re.search(r"\bkTileVecs\b\s*=\s*N8\s*\*\s*32\b", bnorm) is not None
            size_ok = (
                ("DBUF" in expr)
                and (
                    ("128" in expr and "N8" in expr and "32" in expr)
                    or ("kTileVecs" in expr and has_kTile)
                )
            )
            if not size_ok:
                add("R1_U8_SMEMB_KERNEL", "U8 smemb SMEM array must size DBUF?128:N8*32 (<=2048 B)")
            for num in re.findall(r"\b(\d+)\b", expr):
                if int(num) > 128:
                    add("R1_U8_SMEMB_KERNEL", "U8 smemb SMEM array exceeds 128 uint4 / 2048 B")
            if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*" + re.escape(m_sh.group(1)) + r"\s*\)\s*(?:<=|==)\s*2048[uU]?\s*\)", bnorm):
                add("R1_U8_SMEMB_KERNEL", "U8 smemb missing static_assert(sizeof(s_x) <= 2048u)")
        if not re.search(r"\bDBUF\b\s*=\s*\(?\s*N8\s*==\s*2\s*\)?", bnorm):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb must define DBUF = (N8 == 2)")
        if "__shfl" in body_u8:
            add("R1_U8_SMEMB_KERNEL", "U8 smemb forbidden __shfl*")
        if re.search(r"\batomic\w*\s*\(", body_u8):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb forbidden atomic")
        if not (
            re.search(r"\b[A-Za-z_]\w*\s*<<\s*2\b", body_u8)
            and re.search(r">>\s*1\s*\)\s*&\s*3[uU]?\b", body_u8)
            and re.search(r"\^[^;\n]*>>\s*1", body_u8)
        ):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb must use XOR swizzle (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3))")
        if not re.search(r"\b[A-Za-z_]\w*safe\w*\b", body_u8):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb missing safe row clamp (bx_r_safe)")
        if "0x80808080" not in body_u8.lower():
            add("R1_U8_SMEMB_KERNEL", "U8 smemb missing 0x80808080 lane fill")
        if not re.search(r"\b(?:wc|w_cur|wcur|w0)\s*=\s*(?:wn|w_next|wnext|w1)\s*;", body_u8):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb missing unconditional wc = wn PHI merge")
        if not re.search(r"uint32_t\s*\(\s*k\s*\)\s*\*\s*16384[uU]?", bnorm):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb missing bias_c = uint32_t(k) * 16384u")
        if not re.search(r"\(\s*\(\s*wsu\s*\+\s*x_sums\s*\[\s*nr_safe\s*\]\s*\)\s*<<\s*7\s*\)", bnorm):
            add("R1_U8_SMEMB_KERNEL", "U8 smemb missing ((wsu + x_sums[nr_safe]) << 7) epilogue term")

    # ---- Env switches ----
    _, env_u4_full, _ = slice_fn(u4, "imma_musa_u4_dense_souter_smemb_enabled")
    _check_env_fn(env_u4_full, U4_ENV, "R1_U4_SMEMB_ENV", add, "U4 smemb", default_on=False)
    _, env_u8_full, _ = slice_fn(u8, "musa_u8_dense_souter_smemb_enabled")
    _check_env_fn(env_u8_full, U8_ENV, "R1_U8_SMEMB_ENV", add, "U8 smemb", default_on=True)

    # ---- U4 host dispatch ----
    _, _, host_u4 = slice_fn(u4, "imma_u4_dense_decode_prequant")
    if host_u4 is None:
        add("R1_U4_SMEMB_HOST", "imma_u4_dense_decode_prequant missing")
    else:
        hn = norm(host_u4)
        pos_gate = hn.find("imma_musa_u4_dense_souter_smemb_enabled()")
        pos_old = hn.find("imma_u4_c64_souter_decode_n8_kernel")
        if pos_gate < 0:
            add("R1_U4_SMEMB_HOST", "U4 host missing smemb env gate call")
            u4_region = hn
        else:
            start = max(0, pos_gate - 600)
            end = pos_old if pos_old > pos_gate else min(len(hn), pos_gate + 1400)
            u4_region = hn[start:end]
        for pat, desc in [
            (r"cx\.rows\s*>\s*8|cx\.rows\s*>=\s*9", "cx.rows >= 9 (or > 8)"),
            (r"cx\.rows\s*<\s*17|cx\.rows\s*<=\s*16", "cx.rows <= 16 (or < 17)"),
            (r"\(\s*n_pad\s*&\s*15[uU]?\s*\)\s*==\s*0", "(n_pad & 15) == 0"),
            (r"\(\s*w\.n_in\s*&\s*127[uU]?\s*\)\s*==\s*0", "(w.n_in & 127) == 0"),
            (r"reinterpret_cast\s*<[^>]+>\s*\(\s*cx\.x_u32\s*\)\s*&\s*15[uU]?", "16B alignment guard on cx.x_u32"),
        ]:
            if not re.search(pat, u4_region):
                add("R1_U4_SMEMB_HOST", f"U4 host missing gate: {desc}")
        if not re.search(r"blocks_\w+\s*=\s*n_pad\s*(?:>>\s*4|/\s*16)\b", u4_region):
            add("R1_U4_SMEMB_HOST", "U4 host missing blocks = n_pad >> 4")
        if not re.search(
            r"imma_u4_c64_souter_smemb_decode_n8_kernel\s*<\s*2\s*,\s*true\s*>\s*<<<\s*blocks_\w+\s*,\s*128\s*,\s*0\s*,\s*(?:st|s|stream)\s*>>>",
            u4_region,
        ):
            add("R1_U4_SMEMB_HOST", "U4 host missing <2,true> launch")
        if not re.search(
            r"imma_u4_c64_souter_smemb_decode_n8_kernel\s*<\s*2\s*,\s*false\s*>\s*<<<\s*blocks_\w+\s*,\s*128\s*,\s*0\s*,\s*(?:st|s|stream)\s*>>>",
            u4_region,
        ):
            add("R1_U4_SMEMB_HOST", "U4 host missing <2,false> launch")
        if not re.search(r"if\s*\(\s*cx\.rows\s*==\s*16\s*\)", u4_region):
            add("R1_U4_SMEMB_HOST", "U4 host missing rows==16 FIXED_FULL branch")
        pos_new = hn.find("imma_u4_c64_souter_smemb_decode_n8_kernel")
        if pos_new >= 0 and pos_old >= 0 and pos_new > pos_old:
            add("R1_U4_SMEMB_HOST", "U4 smemb dispatch must precede original souter dispatch")
        if "imma_musa_u4_dense_souter_enabled()" not in hn or pos_old < 0:
            add("R1_U4_SMEMB_FALLBACK", "U4 original souter fallback dispatch missing")

    # ---- U8 host dispatch ----
    _, _, host_u8 = slice_fn(u8, "imma_u8_decode_prequant")
    if host_u8 is None:
        add("R1_U8_SMEMB_HOST", "imma_u8_decode_prequant missing")
    else:
        hn = norm(host_u8)
        pos_gate = hn.find("musa_u8_dense_souter_smemb_enabled()")
        pos_old = hn.find("imma_u8_c64_souter_decode_n8_kernel")
        if pos_gate < 0:
            add("R1_U8_SMEMB_HOST", "U8 host missing smemb env gate call")
            u8_region = hn
        else:
            start = max(0, pos_gate - 600)
            end = pos_old if pos_old > pos_gate else min(len(hn), pos_gate + 1600)
            u8_region = hn[start:end]
        for pat, desc in [
            (r"cx\.rows\s*>=\s*9|cx\.rows\s*>\s*8", "cx.rows >= 9 (or > 8)"),
            (r"cx\.rows\s*<=\s*32|cx\.rows\s*<\s*33", "cx.rows <= 32 (or < 33)"),
            (r"\(\s*n_pad\s*&\s*15[uU]?\s*\)\s*==\s*0", "(n_pad & 15) == 0"),
            (r"\(\s*w\.n_in\s*&\s*63[uU]?\s*\)\s*==\s*0", "(w.n_in & 63) == 0"),
            (r"reinterpret_cast\s*<[^>]+>\s*\(\s*cx\.x_u32\s*\)\s*&\s*15[uU]?", "16B alignment guard on cx.x_u32"),
        ]:
            if not re.search(pat, u8_region):
                add("R1_U8_SMEMB_HOST", f"U8 host missing gate: {desc}")
        if not re.search(r"blocks_\w+\s*=\s*n_pad\s*(?:>>\s*4|/\s*16)\b", u8_region):
            add("R1_U8_SMEMB_HOST", "U8 host missing blocks = n_pad >> 4")
        for targ in ("2, true", "2, false", "3, false", "4, true", "4, false"):
            a, b = [x.strip() for x in targ.split(",")]
            pat = (
                r"imma_u8_c64_souter_smemb_decode_n8_kernel\s*<\s*"
                + a
                + r"\s*,\s*"
                + b
                + r"\s*>\s*<<<\s*blocks_\w+\s*,\s*128\s*,\s*0\s*,\s*(?:st|s|stream)\s*>>>"
            )
            if not re.search(pat, u8_region):
                add("R1_U8_SMEMB_HOST", f"U8 host missing launch <{targ}>")
        if not re.search(r"if\s*\(\s*cx\.rows\s*==\s*32\s*\)", u8_region):
            add("R1_U8_SMEMB_HOST", "U8 host missing rows==32 FIXED_FULL branch")
        pos_new = hn.find("imma_u8_c64_souter_smemb_decode_n8_kernel")
        if pos_new >= 0 and pos_old >= 0 and pos_new > pos_old:
            add("R1_U8_SMEMB_HOST", "U8 smemb dispatch must precede original souter dispatch")
        if "musa_u8_dense_souter_enabled()" not in hn or pos_old < 0:
            add("R1_U8_SMEMB_FALLBACK", "U8 original souter fallback dispatch missing")
        if not re.search(r"if\s*\(\s*cx\.rows\s*>\s*32\s*\)", hn):
            add("R1_U8_SMEMB_FALLBACK", "U8 top cx.rows > 32 2x32 recursion block missing")

    return errs


# ============================================================================
# C++20 UBSan 128-fiber multi-schedule oracle + mprotect guard-page proofs
# ============================================================================
ORACLE_PRELUDE = r'''
#define _GNU_SOURCE
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

using std::size_t;

struct Dim3 { int x, y, z; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
};
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return uint4(a, b, c, d);
}

static long long g_imma_issues = 0;
static void __musa_imma_m16n8k16_mma(int32_t* out, const int32_t* a, const int32_t* b, int32_t* acc,
                                     int, int, int, bool, int, int) {
    const uint32_t av = static_cast<uint32_t>(*a);
    const uint32_t bv = static_cast<uint32_t>(*b);
    const uint32_t cv = static_cast<uint32_t>(*acc);
    uint32_t h = cv * 0x9e3779b1u + av * 0x85ebca6bu + bv * 0xc2b2ae35u
               + static_cast<uint32_t>(threadIdx.x + 1) * 0x27d4eb2fu;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    *out = static_cast<int32_t>(h);
    ++g_imma_issues;
}

static constexpr int kFib = 128;
static constexpr size_t kStackSz = 128 * 1024;
struct Fiber {
    ucontext_t ctx;
    char* stack;
    int state;
};
static Fiber g_fib[kFib];
static ucontext_t g_sched_ctx;
static void (*g_kernel_fn)() = nullptr;
static int g_current_lane = 0;
static int g_swaps = 0;
static int g_deadlock = 0;
static bool g_stacks_ready = false;

static void sched_alloc_stacks() {
    if (g_stacks_ready) return;
    for (int i = 0; i < kFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap stack"); std::abort(); }
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks_ready = true;
}
static void fiber_entry() {
    const int lane = g_current_lane;
    g_kernel_fn();
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
    std::abort();
}
static inline void __syncthreads() {
    const int lane = g_current_lane;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}
static void run_cta(void (*launcher)(), int bx, int sched_mode) {
    sched_alloc_stacks();
    g_kernel_fn = launcher;
    g_deadlock = 0;
    g_swaps = 0;
    blockIdx = {bx, 0, 0};
    for (int i = 0; i < kFib; ++i) {
        g_fib[i].state = 0;
        if (getcontext(&g_fib[i].ctx) != 0) { std::perror("getcontext"); std::abort(); }
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[i].ctx, fiber_entry, 0);
    }
    int phase = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0;
        for (int i = 0; i < kFib; ++i) {
            if (g_fib[i].state == 0) ++ready;
            else if (g_fib[i].state == 1) ++barr;
            else ++done;
        }
        if (done == kFib) break;
        if (g_swaps > 20000000) { g_deadlock = 1; break; }
        if (ready == 0) {
            if (barr == kFib) {
                for (int i = 0; i < kFib; ++i) g_fib[i].state = 0;
                ++phase;
                continue;
            }
            g_deadlock = 1;
            break;
        }
        int pick = -1;
        if (sched_mode == 0) {
            for (int i = 0; i < kFib; ++i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 1) {
            for (int i = kFib - 1; i >= 0; --i) if (g_fib[i].state == 0) { pick = i; break; }
        } else {
            const int start = (phase * 37 + 11) & (kFib - 1);
            for (int k = 0; k < kFib; ++k) {
                const int idx = (start + k * 53) & (kFib - 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        }
        if (pick < 0) { g_deadlock = 1; break; }
        g_current_lane = pick;
        threadIdx = {pick, 0, 0};
        swapcontext(&g_sched_ctx, &g_fib[pick].ctx);
        ++g_swaps;
    }
    if (g_deadlock) throw std::runtime_error("fiber barrier deadlock / conditional sync");
}
'''

ORACLE_MAIN = r'''
static uint32_t g_rng = 0x13579bdfu;
static uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static float next_scale() {
    const uint32_t r = next_u32();
    const float base = 0.25f + float(r & 0xFFFFu) * (1.0f / 65536.0f);
    return (r & 0x80000000u) ? -base : base;
}

struct U4Args {
    const uint4* w; const float* ws; const uint32_t* wsums;
    const uint32_t* x; const float* xs; const uint32_t* xsums;
    float* y; int n_in; int logical_n_out; int rows; float out_scale;
};
static U4Args g_u4{};
template <bool FF>
static void launch_u4_orig() {
    imma_u4_c64_souter_decode_n8_kernel<2, FF>(
        g_u4.w, g_u4.ws, g_u4.wsums, g_u4.x, g_u4.xs, g_u4.xsums,
        g_u4.y, g_u4.n_in, g_u4.logical_n_out, g_u4.rows, g_u4.out_scale);
}
template <bool FF>
static void launch_u4_new() {
    imma_u4_c64_souter_smemb_decode_n8_kernel<2, FF>(
        g_u4.w, g_u4.ws, g_u4.wsums, g_u4.x, g_u4.xs, g_u4.xsums,
        g_u4.y, g_u4.n_in, g_u4.logical_n_out, g_u4.rows, g_u4.out_scale);
}

struct U8Args {
    const uint4* w; const float* ws; const uint32_t* wsums;
    const uint32_t* x; const float* xs; const uint32_t* xsums;
    float* y; float out_scale; int logical_n_out; int k; int rows;
};
static U8Args g_u8{};
template <int N8, bool FF>
static void launch_u8_orig() {
    imma_u8_c64_souter_decode_n8_kernel<N8, FF>(
        g_u8.w, g_u8.ws, g_u8.wsums, g_u8.x, g_u8.xs, g_u8.xsums,
        g_u8.y, g_u8.out_scale, g_u8.logical_n_out, g_u8.k, g_u8.rows);
}
template <int N8, bool FF>
static void launch_u8_new() {
    imma_u8_c64_souter_smemb_decode_n8_kernel<N8, FF>(
        g_u8.w, g_u8.ws, g_u8.wsums, g_u8.x, g_u8.xs, g_u8.xsums,
        g_u8.y, g_u8.out_scale, g_u8.logical_n_out, g_u8.k, g_u8.rows);
}

static uint32_t g_wit_out[128];
static uint32_t g_wit_g1[128], g_wit_g2[128];
static void wit_barrier_kernel() {
    const int lane = threadIdx.x;
    __shared__ uint32_t sw[128];
    __shared__ uint32_t sw2[128];
    sw[lane] = uint32_t(lane) + 1u;
    __syncthreads();
    sw2[lane] = sw[127 - lane] * 3u + 7u;
    __syncthreads();
    g_wit_out[lane] = sw2[127 - lane];
}
static void wit_nobarrier_kernel() {
    const int lane = threadIdx.x;
    g_wit_g1[lane] = uint32_t(lane) + 1u;
    g_wit_g2[lane] = g_wit_g1[127 - lane] * 3u + 7u;
    g_wit_out[lane] = g_wit_g2[127 - lane];
}

static std::string run_u4_case(int rows, int n_in, int n_pad, int logical, float out_scale, int seed) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    g_rng = 0x13579bdfu ^ uint32_t(seed * 0x9e3779b1u);
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k128) * 256u);
    for (auto& v : w) v = make_uint4(next_u32(), next_u32(), next_u32(), next_u32());
    std::vector<float> ws(n_pad), xs(rows);
    std::vector<uint32_t> wsums(n_pad), xsums(rows);
    std::vector<uint32_t> x(size_t(rows) * size_t(k_u32));
    for (int i = 0; i < n_pad; ++i) { ws[i] = next_scale(); wsums[i] = next_u32(); }
    for (int i = 0; i < rows; ++i) { xs[i] = next_scale(); xsums[i] = next_u32(); }
    for (auto& v : x) v = next_u32();
    const size_t y_n = size_t(rows) * size_t(logical);
    std::vector<float> y_orig(y_n, -7.25f), y_fwd(y_n, -7.25f), y_rev(y_n, -7.25f), y_shuf(y_n, -7.25f);
    const bool ff = (rows == 16);
    const long long exp_issues = (long long)blocks * 128LL * 2LL * 8LL * (long long)k128;

    g_imma_issues = 0;
    for (int bx = 0; bx < blocks; ++bx) {
        g_u4 = {w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                y_orig.data(), n_in, logical, rows, out_scale};
        if (ff) run_cta(&launch_u4_orig<true>, bx, 0);
        else run_cta(&launch_u4_orig<false>, bx, 0);
    }
    if (g_imma_issues != exp_issues) {
        return "U4 orig issue mismatch got=" + std::to_string(g_imma_issues) + " exp=" + std::to_string(exp_issues);
    }
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<float>& yy = (mode == 0 ? y_fwd : (mode == 1 ? y_rev : y_shuf));
        g_imma_issues = 0;
        for (int bx = 0; bx < blocks; ++bx) {
            g_u4 = {w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    yy.data(), n_in, logical, rows, out_scale};
            if (ff) run_cta(&launch_u4_new<true>, bx, mode);
            else run_cta(&launch_u4_new<false>, bx, mode);
        }
        if (g_imma_issues != exp_issues) {
            return "U4 new mode " + std::to_string(mode) + " issue mismatch got=" + std::to_string(g_imma_issues) +
                   " exp=" + std::to_string(exp_issues);
        }
        if (std::memcmp(y_orig.data(), yy.data(), y_n * sizeof(float)) != 0) {
            for (size_t i = 0; i < y_n; ++i) {
                if (std::memcmp(&y_orig[i], &yy[i], sizeof(float)) != 0) {
                    return "U4 new mode " + std::to_string(mode) + " output mismatch at " + std::to_string(i);
                }
            }
            return "U4 new mode mismatch";
        }
    }
    return "";
}

static std::string run_u8_case(int rows, int n_in, int n_pad, int logical, float out_scale, int seed) {
    const int k64 = n_in >> 6;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    const int n8 = (rows + 7) / 8;
    g_rng = 0x13579bdfu ^ uint32_t(seed * 0x9e3779b1u);
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k64) * 256u);
    for (auto& v : w) v = make_uint4(next_u32(), next_u32(), next_u32(), next_u32());
    std::vector<float> ws(n_pad), xs(rows);
    std::vector<uint32_t> wsums(n_pad), xsums(rows);
    std::vector<uint32_t> x(size_t(rows) * size_t(k_u32));
    for (int i = 0; i < n_pad; ++i) { ws[i] = next_scale(); wsums[i] = next_u32(); }
    for (int i = 0; i < rows; ++i) { xs[i] = next_scale(); xsums[i] = next_u32(); }
    for (auto& v : x) v = next_u32();
    const size_t y_n = size_t(rows) * size_t(logical);
    std::vector<float> y_orig(y_n, -7.25f), y_fwd(y_n, -7.25f), y_rev(y_n, -7.25f), y_shuf(y_n, -7.25f);
    const long long exp_issues = (long long)blocks * 128LL * (long long)n8 * 4LL * (long long)k64;

    auto run_orig = [&](int bx, int mode, float* yp) {
        g_u8 = {w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                yp, out_scale, logical, n_in, rows};
        if (rows == 16) run_cta(&launch_u8_orig<2, true>, bx, mode);
        else if (rows < 16) run_cta(&launch_u8_orig<2, false>, bx, mode);
        else if (rows <= 24) run_cta(&launch_u8_orig<3, false>, bx, mode);
        else if (rows == 32) run_cta(&launch_u8_orig<4, true>, bx, mode);
        else run_cta(&launch_u8_orig<4, false>, bx, mode);
    };
    auto run_new = [&](int bx, int mode, float* yp) {
        g_u8 = {w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                yp, out_scale, logical, n_in, rows};
        if (rows == 16) run_cta(&launch_u8_new<2, true>, bx, mode);
        else if (rows < 16) run_cta(&launch_u8_new<2, false>, bx, mode);
        else if (rows <= 24) run_cta(&launch_u8_new<3, false>, bx, mode);
        else if (rows == 32) run_cta(&launch_u8_new<4, true>, bx, mode);
        else run_cta(&launch_u8_new<4, false>, bx, mode);
    };

    g_imma_issues = 0;
    for (int bx = 0; bx < blocks; ++bx) run_orig(bx, 0, y_orig.data());
    if (g_imma_issues != exp_issues) {
        return "U8 orig issue mismatch got=" + std::to_string(g_imma_issues) + " exp=" + std::to_string(exp_issues);
    }
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<float>& yy = (mode == 0 ? y_fwd : (mode == 1 ? y_rev : y_shuf));
        g_imma_issues = 0;
        for (int bx = 0; bx < blocks; ++bx) run_new(bx, mode, yy.data());
        if (g_imma_issues != exp_issues) {
            return "U8 new mode " + std::to_string(mode) + " issue mismatch got=" + std::to_string(g_imma_issues) +
                   " exp=" + std::to_string(exp_issues);
        }
        if (std::memcmp(y_orig.data(), yy.data(), y_n * sizeof(float)) != 0) {
            for (size_t i = 0; i < y_n; ++i) {
                if (std::memcmp(&y_orig[i], &yy[i], sizeof(float)) != 0) {
                    return "U8 new mode " + std::to_string(mode) + " output mismatch at " + std::to_string(i);
                }
            }
            return "U8 new mode mismatch";
        }
    }
    return "";
}

static int run_oob_u4(int rows, int n_in, int n_pad, int logical) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    const size_t x_bytes = size_t(rows) * size_t(n_in);
    const size_t page = 4096;
    const size_t data_pages = (x_bytes + page - 1) / page;
    const size_t total = (data_pages + 1) * page;
    char* region = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (region == MAP_FAILED) return 3;
    char* guard = region + data_pages * page;
    if (mprotect(guard, page, PROT_NONE) != 0) return 4;
    uint32_t* x = reinterpret_cast<uint32_t*>(guard - x_bytes);
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k128) * 256u);
    for (auto& v : w) v = make_uint4(1u, 2u, 3u, 4u);
    std::vector<float> ws(n_pad, 1.0f), xs(rows, 1.0f);
    std::vector<uint32_t> wsums(n_pad, 0u), xsums(rows, 0u);
    std::vector<float> y(size_t(rows) * size_t(logical), 0.0f);
    for (size_t i = 0; i < size_t(rows) * size_t(k_u32); ++i) x[i] = 0x01010101u;
    for (int bx = 0; bx < blocks; ++bx) {
        g_u4 = {w.data(), ws.data(), wsums.data(), x, xs.data(), xsums.data(),
                y.data(), n_in, logical, rows, 1.0f};
        if (rows == 16) run_cta(&launch_u4_new<true>, bx, 1);
        else run_cta(&launch_u4_new<false>, bx, 1);
    }
    std::printf("OOB_OK\n");
    return 0;
}

static int run_oob_u8(int rows, int n_in, int n_pad, int logical) {
    const int k64 = n_in >> 6;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    const size_t x_bytes = size_t(rows) * size_t(n_in);
    const size_t page = 4096;
    const size_t data_pages = (x_bytes + page - 1) / page;
    const size_t total = (data_pages + 1) * page;
    char* region = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (region == MAP_FAILED) return 3;
    char* guard = region + data_pages * page;
    if (mprotect(guard, page, PROT_NONE) != 0) return 4;
    uint32_t* x = reinterpret_cast<uint32_t*>(guard - x_bytes);
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k64) * 256u);
    for (auto& v : w) v = make_uint4(1u, 2u, 3u, 4u);
    std::vector<float> ws(n_pad, 1.0f), xs(rows, 1.0f);
    std::vector<uint32_t> wsums(n_pad, 0u), xsums(rows, 0u);
    std::vector<float> y(size_t(rows) * size_t(logical), 0.0f);
    for (size_t i = 0; i < size_t(rows) * size_t(k_u32); ++i) x[i] = 0x01010101u;
    for (int bx = 0; bx < blocks; ++bx) {
        g_u8 = {w.data(), ws.data(), wsums.data(), x, xs.data(), xsums.data(),
                y.data(), 1.0f, logical, n_in, rows};
        if (rows == 16) run_cta(&launch_u8_new<2, true>, bx, 1);
        else if (rows < 16) run_cta(&launch_u8_new<2, false>, bx, 1);
        else if (rows <= 24) run_cta(&launch_u8_new<3, false>, bx, 1);
        else if (rows == 32) run_cta(&launch_u8_new<4, true>, bx, 1);
        else run_cta(&launch_u8_new<4, false>, bx, 1);
    }
    std::printf("OOB_OK\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--oob") == 0) {
            if (argc < 7) return 2;
            const bool is_u8 = std::strcmp(argv[2], "u8") == 0;
            const int rows = std::atoi(argv[3]);
            const int n_in = std::atoi(argv[4]);
            const int n_pad = std::atoi(argv[5]);
            const int logical = std::atoi(argv[6]);
            return is_u8 ? run_oob_u8(rows, n_in, n_pad, logical)
                         : run_oob_u4(rows, n_in, n_pad, logical);
        }
        // Dynamic negative witness: a kernel with a missing barrier between
        // SMEM write and read must produce wrong results under the fiber scheduler.
        for (int i = 0; i < 128; ++i) { g_wit_g1[i] = 0u; g_wit_g2[i] = 0u; g_wit_out[i] = 0u; }
        run_cta(&wit_barrier_kernel, 0, 0);
        for (int i = 0; i < 128; ++i) {
            const uint32_t exp = uint32_t(i + 1) * 3u + 7u;
            if (g_wit_out[i] != exp) {
                std::fprintf(stderr, "witness barrier kernel mismatch at %d: got=%u exp=%u\n",
                             i, g_wit_out[i], exp);
                return 1;
            }
        }
        for (int mode = 0; mode < 2; ++mode) {
            for (int i = 0; i < 128; ++i) { g_wit_g1[i] = 0u; g_wit_g2[i] = 0u; g_wit_out[i] = 0u; }
            run_cta(&wit_nobarrier_kernel, 0, mode);
            bool mismatched = false;
            for (int i = 0; i < 128; ++i) {
                const uint32_t exp = uint32_t(i + 1) * 3u + 7u;
                if (g_wit_out[i] != exp) mismatched = true;
            }
            if (!mismatched) {
                std::fprintf(stderr, "negative witness failed: missing barrier not detected in mode %d\n", mode);
                return 1;
            }
        }

        struct U4Case { int rows, n_in, n_pad, logical, seed; float scale; };
        const U4Case u4_cases[] = {
            {9,  128, 32, 20, 1,  1.0f},
            {10, 128, 32, 31, 2, -0.75f},
            {13, 256, 32, 37, 3,  0.33f},
            {15, 256, 48, 41, 4, -1.25f},
            {16, 128, 32, 32, 5,  0.5f},
            {16, 256, 48, 37, 6,  1.1f},
            {15, 512, 32, 19, 7, -0.4f},
            {16, 512, 48, 45, 8,  0.9f},
        };
        for (const auto& c : u4_cases) {
            std::string err = run_u4_case(c.rows, c.n_in, c.n_pad, c.logical, c.scale, c.seed);
            if (!err.empty()) {
                std::fprintf(stderr, "U4 case rows=%d n_in=%d n_pad=%d n_out=%d: %s\n",
                             c.rows, c.n_in, c.n_pad, c.logical, err.c_str());
                return 1;
            }
        }

        struct U8Case { int rows, n_in, n_pad, logical, seed; float scale; };
        const U8Case u8_cases[] = {
            {9,  64,  32, 20, 11,  1.0f},
            {15, 64,  32, 31, 12, -0.6f},
            {16, 64,  32, 32, 13,  0.8f},
            {16, 128, 48, 37, 14,  1.3f},
            {17, 64,  32, 20, 15, -1.1f},
            {24, 256, 48, 41, 16,  0.5f},
            {25, 128, 32, 31, 17,  0.25f},
            {31, 512, 32, 20, 18,  1.0f},
            {32, 64,  32, 32, 19,  0.7f},
            {32, 256, 48, 37, 20, -0.35f},
        };
        for (const auto& c : u8_cases) {
            std::string err = run_u8_case(c.rows, c.n_in, c.n_pad, c.logical, c.scale, c.seed);
            if (!err.empty()) {
                std::fprintf(stderr, "U8 case rows=%d n_in=%d n_pad=%d n_out=%d: %s\n",
                             c.rows, c.n_in, c.n_pad, c.logical, err.c_str());
                return 1;
            }
        }

        // Bit-flip negative witness: 1-bit output corruption must be caught by memcmp.
        float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        if (std::memcmp(a, b, sizeof(a)) != 0) { std::fprintf(stderr, "equal witness failed\n"); return 1; }
        uint32_t ub = 0x3f800000u;
        std::memcpy(&b[1], &ub, 4);
        if (std::memcmp(a, b, sizeof(a)) == 0) { std::fprintf(stderr, "bit-flip witness failed\n"); return 1; }

        std::printf("ORACLE_OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
}
'''

ENV_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#ifdef __linux__
#include <sys/prctl.h>
#endif

@FN_U4@

@FN_U8@

int main(int argc, char** argv) {
#ifdef __linux__
    // Disable core-dump piping to systemd-coredump so expected SIGABRT returns in ~2ms instead of stalling.
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    if (argc < 2) return 2;
    bool r = false;
    const char* env_name = nullptr;
    if (std::strcmp(argv[1], "u4") == 0) {
        env_name = "HERD_MUSA_U4_DENSE_SOUTER_SMEMB";
        r = imma_musa_u4_dense_souter_smemb_enabled();
    } else if (std::strcmp(argv[1], "u8") == 0) {
        env_name = "HERD_MUSA_U8_DENSE_SOUTER_SMEMB";
        r = musa_u8_dense_souter_smemb_enabled();
    } else {
        return 2;
    }
    // Verify static-const once-per-process latch: mutating env after first read must NOT alter value or abort.
    setenv(env_name, "bogus_after_init", 1);
    const bool r2 = (std::strcmp(argv[1], "u4") == 0)
        ? imma_musa_u4_dense_souter_smemb_enabled()
        : musa_u8_dense_souter_smemb_enabled();
    if (r2 != r) {
        std::fprintf(stderr, "NON_IDEMPOTENT_ENV_CACHE %s: %d != %d\n", env_name, int(r), int(r2));
        return 3;
    }
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''


def compile_cpp(source: str, path: pathlib.Path, *flags: str) -> pathlib.Path:
    res = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-fno-fast-math", "-ffp-contract=off",
         "-fsanitize=undefined", "-fno-sanitize-recover=all", *flags,
         "-x", "c++", "-", "-o", str(path)],
        input=source, text=True, capture_output=True, timeout=120,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed:\n{res.stderr}")
    return path


# ============================================================================
# SMEM bank-conflict checks (word-level 32 banks, 32-lane warp)
# ============================================================================
def _max_bank_multiplicity(banks):
    return max(Counter(b % 32 for b in banks).values())


def u4_write_bank_conflicts():
    res = []
    for base_r in range(0, 16, 4):
        vals = []
        for lane in range(32):
            bx_r = base_r + (lane >> 3)
            bx_q = lane & 7
            wr = (bx_r << 3) | (bx_q ^ (bx_r & 7))
            vals.append(wr % 32)
        res.append(_max_bank_multiplicity(vals))
    return max(res)


def u4_read_bank_conflicts(naive_mask=False):
    res = []
    for q in range(8):
        for nb in (0, 1):
            banks = []
            for lane in range(32):
                b_c8 = lane >> 2
                b_k4 = lane & 3
                r = nb * 8 + b_c8
                mask = (r & 3) if naive_mask else (r & 7)
                phys = (r << 3) | (q ^ mask)
                banks.append((4 * phys + b_k4) % 32)
            res.append(_max_bank_multiplicity(banks))
    return max(res)


def u8_write_bank_conflicts():
    res = []
    for base_r in range(0, 32, 8):
        vals = []
        for lane in range(32):
            bx_r = base_r + (lane >> 2)
            bx_q = lane & 3
            wr = (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3))
            vals.append(wr % 32)
        res.append(_max_bank_multiplicity(vals))
    return max(res)


def u8_read_bank_conflicts(naive_mask=False):
    res = []
    for q in range(4):
        for nb in (0, 1):
            banks = []
            for lane in range(32):
                b_c8 = lane >> 2
                b_k4 = lane & 3
                r = nb * 8 + b_c8
                mask = ((r & 3) if naive_mask else ((r >> 1) & 3))
                phys = (r << 2) | (q ^ mask)
                banks.append((4 * phys + b_k4) % 32)
            res.append(_max_bank_multiplicity(banks))
    return max(res)


# ============================================================================
# R4 mutant mutation helpers (regex based, single-fault)
# ============================================================================
def _sub_first(src: str, pattern: str, repl: str, flags=0) -> str:
    new, n = re.subn(pattern, repl, src, count=1, flags=flags)
    if n != 1:
        raise AssertionError(f"mutation anchor not found for pattern: {pattern!r}")
    return new


class TestWaveX38DenseSouterSmemb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u4_raw = U4_SRC.read_text(encoding="utf-8")
        cls.u8_raw = U8_SRC.read_text(encoding="utf-8")
        cls.u4_clean = strip_comments(cls.u4_raw)
        cls.u8_clean = strip_comments(cls.u8_raw)
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        td = pathlib.Path(cls.tmpdir.name)

        # Env probe
        cls.env_exe = None
        cls.env_build_err = ""
        try:
            _, env_u4, _ = slice_fn(cls.u4_clean, "imma_musa_u4_dense_souter_smemb_enabled")
            _, env_u8, _ = slice_fn(cls.u8_clean, "musa_u8_dense_souter_smemb_enabled")
            if env_u4 is None or env_u8 is None:
                raise AssertionError("env switch function(s) missing")
            env_src = (ENV_PROBE_TEMPLATE
                       .replace("@FN_U4@", env_u4)
                       .replace("@FN_U8@", env_u8))
            cls.env_exe = compile_cpp(env_src, td / "env_probe")
        except AssertionError as e:
            cls.env_build_err = str(e)

        # Main 128-fiber oracle
        cls.oracle_exe = None
        cls.oracle_build_err = ""
        try:
            helper_u4 = extract_template_def(cls.u4_clean, "imma_u8_m16n8k16")
            u4_orig = extract_template_def(cls.u4_clean, "imma_u4_c64_souter_decode_n8_kernel")
            u4_new = extract_template_def(cls.u4_clean, "imma_u4_c64_souter_smemb_decode_n8_kernel")
            u8_orig = extract_template_def(cls.u8_clean, "imma_u8_c64_souter_decode_n8_kernel")
            u8_new = extract_template_def(cls.u8_clean, "imma_u8_c64_souter_smemb_decode_n8_kernel")
            oracle_src = (ORACLE_PRELUDE
                          + "\n" + helper_u4
                          + "\n" + u4_orig
                          + "\n" + u4_new
                          + "\n" + u8_orig
                          + "\n" + u8_new
                          + "\n" + ORACLE_MAIN)
            cls.oracle_exe = compile_cpp(oracle_src, td / "oracle")
        except AssertionError as e:
            cls.oracle_build_err = str(e)

    def test_r1_static_and_resource_audit(self):
        errs = audit_source(self.u4_clean, self.u8_clean)
        if errs:
            self.fail("R1 static violations: " + "; ".join(f"[{c}] {m}" for c, m in errs))

    def test_r2_fail_closed_env_cct(self):
        if self.env_exe is None:
            self.fail("env probe build failed:\n" + self.env_build_err)
        invalid_cases = [
            ("2", True, None),
            ("true", True, None),
            ("false", True, None),
            (" 1", True, None),
            (" 0", True, None),
            ("1 ", True, None),
            ("0 ", True, None),
            ("10", True, None),
            ("01", True, None),
            ("00", True, None),
            ("-1", True, None),
            ("yes", True, None),
        ]
        # Asymmetric defaults: U4 is fail-closed default OFF ("0"), U8 is fail-closed default ON ("1").
        # Bidirectional cross-env isolation: vary sibling switch across BOTH {"0", "1"} for valid/default
        # states to catch accidental crosstalk, AND/OR coupling, or swapped env names.
        # Tuple layout: (arg, env_name, val, peer_env, peer_val, expect_abort, expect_out)
        table = []
        for val, expect_out in ((None, "0"), ("", "0"), ("0", "0"), ("1", "1")):
            for peer_val in ("0", "1"):
                table.append(("u4", U4_ENV, val, U8_ENV, peer_val, False, expect_out))
        for val, expect_abort, expect_out in invalid_cases:
            table.append(("u4", U4_ENV, val, U8_ENV, "1", expect_abort, expect_out))
        for val, expect_out in ((None, "1"), ("", "1"), ("0", "0"), ("1", "1")):
            for peer_val in ("0", "1"):
                table.append(("u8", U8_ENV, val, U4_ENV, peer_val, False, expect_out))
        for val, expect_abort, expect_out in invalid_cases:
            table.append(("u8", U8_ENV, val, U4_ENV, "0", expect_abort, expect_out))

        for arg, env_name, val, peer_env, peer_val, expect_abort, expect_out in table:
            with self.subTest(switch=env_name, value=val, peer=f"{peer_env}={peer_val}"):
                env = {k: v for k, v in os.environ.items() if k not in (U4_ENV, U8_ENV)}
                env[peer_env] = peer_val
                if val is not None:
                    env[env_name] = val
                r = subprocess.run(
                    [str(self.env_exe), arg],
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                if expect_abort:
                    self.assertEqual(r.returncode, -signal.SIGABRT,
                                     f"{env_name}={val!r}: expected SIGABRT, got rc={r.returncode} err={r.stderr!r}")
                    self.assertIn(env_name, r.stderr,
                                  f"{env_name}={val!r}: stderr must name env var: {r.stderr!r}")
                else:
                    self.assertEqual(r.returncode, 0, f"{env_name}={val!r}: {r.stderr}")
                    self.assertEqual(r.stdout.strip(), expect_out,
                                     f"{env_name}={val!r}: expected {expect_out}")

    def test_r3_fiber_0ulp_oracle_and_bank_conflict(self):
        if self.oracle_exe is None:
            self.fail("oracle build failed:\n" + self.oracle_build_err)
        r = subprocess.run([str(self.oracle_exe)], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0,
                         f"128-fiber UBSan 0-ULP oracle failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        self.assertIn("ORACLE_OK", r.stdout)

        # SMEM bank-conflict proofs (0-way write & read, plus U8 naive 2-way witness).
        self.assertEqual(u4_write_bank_conflicts(), 1, "U4 write swizzle must be 0-way bank conflict")
        self.assertEqual(u4_read_bank_conflicts(False), 1, "U4 read swizzle must be 0-way bank conflict")
        self.assertGreaterEqual(u4_read_bank_conflicts(True), 2, "U4 naive mask witness must conflict")
        self.assertEqual(u8_write_bank_conflicts(), 1, "U8 write swizzle must be 0-way bank conflict")
        self.assertEqual(u8_read_bank_conflicts(False), 1, "U8 read swizzle must be 0-way bank conflict")
        self.assertEqual(u8_read_bank_conflicts(True), 2, "U8 naive bx_r&3 witness must be 2-way conflict")

    def test_r3b_oob_guard_page(self):
        if self.oracle_exe is None:
            self.fail("oracle build failed:\n" + self.oracle_build_err)
        u4_cases = [(9, 128, 32, 20), (13, 128, 32, 31), (15, 128, 32, 19), (9, 256, 32, 20)]
        u8_cases = [(9, 64, 32, 20), (15, 64, 32, 31), (16, 64, 32, 32),
                    (17, 64, 32, 20), (24, 256, 48, 41), (25, 128, 32, 31), (31, 512, 32, 20)]
        for kind, cases in (("u4", u4_cases), ("u8", u8_cases)):
            for rows, n_in, n_pad, logical in cases:
                with self.subTest(kind=kind, rows=rows, n_in=n_in, n_pad=n_pad):
                    cmd = [str(self.oracle_exe), "--oob", kind,
                           str(rows), str(n_in), str(n_pad), str(logical)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                    self.assertEqual(r.returncode, 0,
                                     f"guard-page OOB test {kind} rows={rows} n_in={n_in}: rc={r.returncode}\n"
                                     f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
                    self.assertIn("OOB_OK", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self):
        u4 = self.u4_clean
        u8 = self.u8_clean
        mutants = []

        def add(name, mu4, mu8, expected):
            mutants.append((name, mu4, mu8, expected))

        def slice_text(src, name, idx=1):
            parts = slice_fn(src, name)
            if parts[idx] is None:
                raise AssertionError(f"cannot slice {name} for mutation")
            return parts[idx]

        def mutate_in_fn(src, name, fn):
            full = slice_text(src, name, 1)
            return src.replace(full, fn(full), 1)

        # --- Env mutants ---
        def m_u4_env_abort(s):
            return mutate_in_fn(s, "imma_musa_u4_dense_souter_smemb_enabled",
                                lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "(void)0;", f, count=1))

        add("M01_U4_ENV_ABORT_REMOVED", m_u4_env_abort(u4), u8, "R1_U4_SMEMB_ENV")

        def m_u4_env_default_on(s):
            return mutate_in_fn(s, "imma_musa_u4_dense_souter_smemb_enabled",
                                lambda f: _sub_first(f, r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+false\s*;",
                                                     "if (!v || v[0] == '\\0') return true;"))

        add("M02_U4_ENV_DEFAULT_ON", m_u4_env_default_on(u4), u8, "R1_U4_SMEMB_ENV")

        def m_u8_env_default_off(s):
            return mutate_in_fn(s, "musa_u8_dense_souter_smemb_enabled",
                                lambda f: _sub_first(f, r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+true\s*;",
                                                     "if (!v || v[0] == '\\0') return false;"))

        add("M02b_U8_ENV_DEFAULT_OFF", u4, m_u8_env_default_off(u8), "R1_U8_SMEMB_ENV")

        def m_u4_env_drop_empty(s):
            return mutate_in_fn(s, "imma_musa_u4_dense_souter_smemb_enabled",
                                lambda f: _sub_first(f, r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+false\s*;",
                                                     "if (!v) return false;"))

        add("M02c_U4_ENV_DROP_EMPTY_STR", m_u4_env_drop_empty(u4), u8, "R1_U4_SMEMB_ENV")

        def m_u8_env_name(s):
            return mutate_in_fn(s, "musa_u8_dense_souter_smemb_enabled",
                                lambda f: f.replace(U8_ENV, "HERD_WRONG_ENV"))

        add("M03_U8_ENV_WRONG_NAME", u4, m_u8_env_name(u8), "R1_U8_SMEMB_ENV")

        def m_u8_env_abort(s):
            return mutate_in_fn(s, "musa_u8_dense_souter_smemb_enabled",
                                lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "(void)0;", f, count=1))

        add("M04_U8_ENV_ABORT_REMOVED", u4, m_u8_env_abort(u8), "R1_U8_SMEMB_ENV")

        # --- Kernel mutants ---
        def m_u4_lb(s):
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel",
                                lambda f: f.replace("__launch_bounds__(128, 4)", "__launch_bounds__(128, 2)", 1))

        add("M05_U4_LAUNCH_BOUNDS", m_u4_lb(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_lb(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: f.replace("__launch_bounds__(128, 4)", "__launch_bounds__(128, 2)", 1))

        add("M06_U8_LAUNCH_BOUNDS", u4, m_u8_lb(u8), "R1_U8_SMEMB_KERNEL")

        def m_u4_smem_bloat(s):
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"(__shared__\s+uint4\s+\w+\s*\[\s*)128(\s*\])", r"\g<1>256\2", f, count=1))

        add("M07_U4_SMEM_BLOAT", m_u4_smem_bloat(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_smem_bloat(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"(__shared__\s+uint4\s+\w+\s*\[\s*)([^\]]+)(\s*\])",
                                                 r"\g<1>256\3", f, count=1))

        add("M08_U8_SMEM_BLOAT", u4, m_u8_smem_bloat(u8), "R1_U8_SMEMB_KERNEL")

        def m_u4_shfl(s):
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"\{", "{ __shfl_xor_sync(0u, 1u, 1);", f, count=1))

        add("M09_U4_SHFL_INJECT", m_u4_shfl(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_atomic(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"\{", "{ atomicAdd((unsigned int*)0, 1u);", f, count=1))

        add("M10_U8_ATOMIC_INJECT", u4, m_u8_atomic(u8), "R1_U8_SMEMB_KERNEL")

        def m_u4_swizzle(s):
            def fn(f):
                return _sub_first(f, r"(\^[^;\n]*?&\s*)7([uU]?)", r"\g<1>3\g<2>")
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel", fn)

        add("M11_U4_SWIZZLE_BROKEN", m_u4_swizzle(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_swizzle(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r">>\s*1\s*\)", ">> 0)", f))

        add("M12_U8_SWIZZLE_BROKEN", u4, m_u8_swizzle(u8), "R1_U8_SMEMB_KERNEL")

        def m_u4_safe(s):
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"\b\w*safe\w*\b", "bx_r", f))

        add("M13_U4_SAFE_CLAMP_REMOVED", m_u4_safe(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_safe(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"\b\w*safe\w*\b", "bx_r", f))

        add("M14_U8_SAFE_CLAMP_REMOVED", u4, m_u8_safe(u8), "R1_U8_SMEMB_KERNEL")

        def m_u4_bias(s):
            return mutate_in_fn(s, "imma_u4_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"<<\s*10\b", "<< 9", f, count=1))

        add("M15_U4_EPILOGUE_BIAS", m_u4_bias(u4), u8, "R1_U4_SMEMB_KERNEL")

        def m_u8_bias(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"16384[uU]?", "8192u", f, count=1))

        add("M16_U8_EPILOGUE_BIAS", u4, m_u8_bias(u8), "R1_U8_SMEMB_KERNEL")

        def m_u8_dbuf(s):
            return mutate_in_fn(s, "imma_u8_c64_souter_smemb_decode_n8_kernel",
                                lambda f: re.sub(r"DBUF\s*=\s*\(?\s*N8\s*==\s*2\s*\)?",
                                                 "DBUF = false", f, count=1))

        add("M17_U8_DBUF_BROKEN", u4, m_u8_dbuf(u8), "R1_U8_SMEMB_KERNEL")

        # --- Host mutants ---
        def m_u4_host_gate_removed(s):
            return mutate_in_fn(s, "imma_u4_dense_decode_prequant",
                                lambda f: f.replace("imma_musa_u4_dense_souter_smemb_enabled()", "true", 1))

        add("M18_U4_HOST_ENV_GATE_REMOVED", m_u4_host_gate_removed(u4), u8, "R1_U4_SMEMB_HOST")

        def m_u4_host_align(s):
            def fn(f):
                return re.sub(r"(reinterpret_cast\s*<[^>]+>\s*\(\s*cx\.x_u32\s*\)\s*&\s*)15[uU]?", r"\g<1>0u", f, count=1)
            return mutate_in_fn(s, "imma_u4_dense_decode_prequant", fn)

        add("M19_U4_HOST_ALIGN_GUARD_REMOVED", m_u4_host_align(u4), u8, "R1_U4_SMEMB_HOST")

        def m_u4_host_nin(s):
            return mutate_in_fn(s, "imma_u4_dense_decode_prequant",
                                lambda f: re.sub(r"\(\s*w\.n_in\s*&\s*127[uU]?\s*\)", "(w.n_in & 0u)", f, count=1))

        add("M20_U4_HOST_NIN_GUARD_REMOVED", m_u4_host_nin(u4), u8, "R1_U4_SMEMB_HOST")

        def m_u4_host_launch(s):
            return s.replace("imma_u4_c64_souter_smemb_decode_n8_kernel<", "imma_u4_disabled_smemb<")

        add("M21_U4_HOST_LAUNCH_REMOVED", m_u4_host_launch(u4), u8, "R1_U4_SMEMB_HOST")

        def m_u4_fallback(s):
            return mutate_in_fn(s, "imma_u4_dense_decode_prequant",
                                lambda f: f.replace("imma_u4_c64_souter_decode_n8_kernel<", "imma_u4_disabled_orig<"))

        add("M22_U4_FALLBACK_REMOVED", m_u4_fallback(u4), u8, "R1_U4_SMEMB_FALLBACK")

        def m_u8_host_align(s):
            def fn(f):
                pg = f.find("musa_u8_dense_souter_smemb_enabled()")
                st = max(0, pg - 600) if pg >= 0 else 0
                return f[:st] + re.sub(
                    r"(reinterpret_cast\s*<[^>]+>\s*\(\s*cx\.x_u32\s*\)\s*&\s*)15[uU]?",
                    r"\g<1>0u", f[st:], count=1,
                )
            return mutate_in_fn(s, "imma_u8_decode_prequant", fn)

        add("M23_U8_HOST_ALIGN_GUARD_REMOVED", u4, m_u8_host_align(u8), "R1_U8_SMEMB_HOST")

        def m_u8_host_nin(s):
            def fn(f):
                pg = f.find("musa_u8_dense_souter_smemb_enabled()")
                st = max(0, pg - 600) if pg >= 0 else 0
                return f[:st] + re.sub(r"\(\s*w\.n_in\s*&\s*63[uU]?\s*\)", "(w.n_in & 0u)", f[st:], count=1)
            return mutate_in_fn(s, "imma_u8_decode_prequant", fn)

        add("M24_U8_HOST_NIN_GUARD_REMOVED", u4, m_u8_host_nin(u8), "R1_U8_SMEMB_HOST")

        def m_u8_host_launch(s):
            return s.replace("imma_u8_c64_souter_smemb_decode_n8_kernel<", "imma_u8_disabled_smemb<")

        add("M25_U8_HOST_LAUNCH_REMOVED", u4, m_u8_host_launch(u8), "R1_U8_SMEMB_HOST")

        def m_u8_host_row32(s):
            return mutate_in_fn(s, "imma_u8_decode_prequant",
                                lambda f: re.sub(r"if\s*\(\s*cx\.rows\s*==\s*32\s*\)", "if (cx.rows == 999)", f, count=1))

        add("M26_U8_HOST_FIXED_FULL_BRANCH", u4, m_u8_host_row32(u8), "R1_U8_SMEMB_HOST")

        def m_u8_fallback(s):
            return mutate_in_fn(s, "imma_u8_decode_prequant",
                                lambda f: f.replace("imma_u8_c64_souter_decode_n8_kernel<", "imma_u8_disabled_orig<"))

        add("M27_U8_FALLBACK_REMOVED", u4, m_u8_fallback(u8), "R1_U8_SMEMB_FALLBACK")

        def m_u8_chunk32(s):
            return mutate_in_fn(s, "imma_u8_decode_prequant",
                                lambda f: re.sub(r"if\s*\(\s*cx\.rows\s*>\s*32\s*\)", "if (cx.rows > 999)", f, count=1))

        add("M28_U8_CHUNK32_REMOVED", u4, m_u8_chunk32(u8), "R1_U8_SMEMB_FALLBACK")

        self.assertGreaterEqual(len(mutants), 20)
        for name, mu4, mu8, expected in mutants:
            with self.subTest(mutant=name):
                errs = audit_source(mu4, mu8)
                codes = {c for c, _ in errs}
                self.assertIn(expected, codes,
                              f"mutant {name} not killed by expected {expected}; got codes={sorted(codes)} errs={errs[:6]}")

        # Also verify live source has zero audit violations (after mutations pass).
        live_errs = audit_source(self.u4_clean, self.u8_clean)
        if live_errs:
            self.fail("live source R1 audit failed: " + "; ".join(f"[{c}] {m}" for c, m in live_errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
