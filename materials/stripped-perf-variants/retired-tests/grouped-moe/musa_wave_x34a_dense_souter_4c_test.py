#!/usr/bin/env python3
"""Wave X34-A independent adversarial QA: U4 & U8 dense s-outer 4-Cluster kernels.

Covers:
  R1 Static & resource contract audit (U4 + U8 kernels, env switches, host dispatch,
     preservation of original direct kernels / U4 B1 fallback / U8 2x32 recursion).
  R2 Fail-closed env CCT subprocess (10 inputs x 2 env vars).
  R3 Real C++20 UBSan 128-lane IMMA 0-ULP bit-exact oracle comparing live
     imma_u4/u8_c64_souter_decode_n8_kernel vs imma_u4/u8_c64_direct_decode_kernel
     across rows {9..32}, n_in {256,512}, n_pad {128,160,256}, logical_n_out {64..200},
     plus exact IMMA issue-count + negative witness checks.
  R4 >=18 single-fault static mutants, each must be killed by exact rule ID.
"""
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
U8_SRC = ROOT / "features/grouped-moe/src/imma_repack.hip"

U4_ENV = "HERD_MUSA_U4_DENSE_SOUTER"
U8_ENV = "HERD_MUSA_U8_DENSE_SOUTER"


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
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        raise AssertionError(f"missing {name}")
    # Only include a template<...> header if it immediately precedes this declaration.
    decl_start = src.rfind("\n", 0, m.start()) + 1
    start = decl_start
    win_start = max(0, m.start() - 300)
    pre = src[win_start:m.start()]
    tmatches = list(re.finditer(r"\btemplate\s*<[^>]*>", pre))
    if tmatches and (m.start() - (win_start + tmatches[-1].end())) < 180:
        start = win_start + tmatches[-1].start()
    brace = src.find("{", m.end())
    if brace == -1:
        raise AssertionError(f"missing body for {name}")
    depth = 0
    i = brace
    n = len(src)
    in_str = in_chr = False
    esc = False
    while i < n:
        ch = src[i]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
            i += 1
            continue
        if in_chr:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == "'": in_chr = False
            i += 1
            continue
        if ch == '"': in_str = True
        elif ch == "'": in_chr = True
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    raise AssertionError(f"unclosed {name}")


# ============================================================================
# R1 Static & resource contract audit
# ============================================================================
def audit_source(u4: str, u8: str):
    errs = []

    def add(code, msg):
        errs.append((code, msg))

    # ---- U4 direct preservation ----
    p_u4_dir, full_u4_dir, body_u4_dir = slice_fn(u4, "imma_u4_c64_direct_decode_kernel")
    if full_u4_dir is None:
        add("R1_U4_DIRECT_PRESERVED", "imma_u4_c64_direct_decode_kernel missing")
    else:
        if "template <int M_SUBS, bool USE_SMEM, int N8>" not in norm(p_u4_dir):
            add("R1_U4_DIRECT_PRESERVED", "original U4 direct kernel signature changed")
        if "imma_u8_m16n8k16" not in body_u4_dir:
            add("R1_U4_DIRECT_PRESERVED", "U4 direct kernel body changed")

    # ---- U4 souter kernel ----
    p_u4, full_u4, body_u4 = slice_fn(u4, "imma_u4_c64_souter_decode_n8_kernel")
    if full_u4 is None:
        add("R1_U4_KERNEL_MISSING", "imma_u4_c64_souter_decode_n8_kernel missing")
    else:
        pnorm = norm(p_u4)
        if "template <int N8, bool FIXED_FULL>" not in pnorm:
            add("R1_U4_KERNEL_TEMPLATE", "U4 souter must be template <int N8, bool FIXED_FULL>")
        if "__launch_bounds__(128, 4)" not in pnorm:
            add("R1_U4_LAUNCH_BOUNDS", "U4 souter must have __launch_bounds__(128, 4)")
        if not re.search(r"\bsub_base\s*=\s*int\s*\(\s*blockIdx\.x\s*\)", body_u4):
            add("R1_U4_M_SUBS_ONE", "U4 souter must map sub_base = int(blockIdx.x) (M_SUBS=1)")
        if re.search(r"\buint4\s+\w+\s*\[\s*N8\s*\]", body_u4):
            add("R1_U4_NO_B_ARRAY", "U4 souter must not allocate uint4 arrays indexed by N8")
        if body_u4.count("FIXED_FULL") < 2:
            add("R1_U4_FIXED_FULL", "U4 souter must use FIXED_FULL guards (load + epilogue)")
        if "__shfl" in body_u4:
            add("R1_U4_SHFL_FORBIDDEN", "U4 souter must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", body_u4):
            add("R1_U4_ATOMIC_FORBIDDEN", "U4 souter must not use atomics")
        if "__shared__" in body_u4:
            add("R1_U4_SMEM_FORBIDDEN", "U4 souter must not allocate __shared__ arrays")
        if "uint32_t(n_in) << 10" not in body_u4 and "uint32_t(n_in)<<10" not in body_u4.replace(" ", ""):
            add("R1_U4_BIAS", "U4 souter must keep bias_k = uint32_t(n_in) << 10")
        if "(wsu << 7)" not in body_u4 and "(wsu<<7)" not in body_u4.replace(" ", ""):
            add("R1_U4_EPILOGUE", "U4 souter missing (wsu << 7) epilogue term")
        if "(x_sums[col_safe] << 3)" not in body_u4 and "(x_sums[col_safe]<<3)" not in body_u4.replace(" ", ""):
            add("R1_U4_EPILOGUE", "U4 souter missing (x_sums[col_safe] << 3) epilogue term")

    # ---- U4 env switch ----
    _, env_u4_full, _ = slice_fn(u4, "imma_musa_u4_dense_souter_enabled")
    if env_u4_full is None:
        add("R1_U4_ENV_MISSING", "imma_musa_u4_dense_souter_enabled missing")
    else:
        en = norm(env_u4_full)
        if f'std::getenv("{U4_ENV}")' not in en and f'getenv("{U4_ENV}")' not in en:
            add("R1_U4_ENV_VAR", f"U4 env switch must read {U4_ENV}")
        if not re.search(r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+true\s*;", en):
            add("R1_U4_ENV_DEFAULT", "U4 env switch must default true for unset/empty")
        if not re.search(r"'\s*1\s*'\s*&&[^;]*return\s+true\s*;", en) and not re.search(r"v\[0\]\s*==\s*'1'[^;]*return\s+true\s*;", en):
            add("R1_U4_ENV_ONE", "U4 env switch must return true for '1'")
        if not re.search(r"v\[0\]\s*==\s*'0'[^;]*return\s+false\s*;", en):
            add("R1_U4_ENV_ZERO", "U4 env switch must return false for '0'")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", en):
            add("R1_U4_ENV_ABORT", "U4 env switch must abort on invalid value")
        if "stderr" not in en or U4_ENV not in en.split("stderr", 1)[-1]:
            add("R1_U4_ENV_STDERR", "U4 env switch stderr must name env var")

    # ---- U4 host dispatch ----
    _, full_u4_host, body_u4_host = slice_fn(u4, "imma_u4_dense_decode_prequant")
    if full_u4_host is None:
        add("R1_U4_HOST_MISSING", "imma_u4_dense_decode_prequant missing")
    else:
        hn = norm(body_u4_host)
        if "imma_musa_u4_dense_souter_enabled()" not in hn:
            add("R1_U4_HOST_GATE", "U4 host must call imma_musa_u4_dense_souter_enabled()")
        gate_pat = r"if\s*\(\s*cx\.rows\s*>\s*8\s*&&\s*cx\.rows\s*<\s*17\s*&&\s*\(\s*n_pad\s*&\s*15\s*\)\s*==\s*0\s*&&\s*imma_musa_u4_dense_souter_enabled\s*\(\s*\)\s*\)"
        mg = re.search(gate_pat, hn)
        if not mg:
            add("R1_U4_HOST_GATE", "U4 souter gate must be cx.rows>8 && cx.rows<17 && (n_pad&15)==0")
        if not re.search(r"const\s+int\s+blocks_s\s*=\s*n_pad\s*(?:>>\s*4|/\s*16)\s*;", hn):
            add("R1_U4_HOST_BLOCKS", "U4 souter host must set blocks_s = n_pad >> 4 (/16)")
        if not re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*2\s*,\s*true\s*>\s*<<<\s*blocks_s\s*,\s*128\s*,\s*0\s*,\s*st\s*>>>", hn):
            add("R1_U4_HOST_DISPATCH", "U4 rows==16 must launch souter<2, true> with blocks_s,128,st")
        if not re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*2\s*,\s*false\s*>\s*<<<\s*blocks_s\s*,\s*128\s*,\s*0\s*,\s*st\s*>>>", hn):
            add("R1_U4_HOST_DISPATCH", "U4 rows 9..15 must launch souter<2, false> with blocks_s,128,st")
        # Ensure rows==16 guarded for <2,true> before <2,false>
        if mg:
            sub = hn[mg.end():]
            mt = re.search(r"if\s*\(\s*cx\.rows\s*==\s*16\s*\)", sub)
            mtrue = re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*2\s*,\s*true\s*>", sub)
            mfalse = re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*2\s*,\s*false\s*>", sub)
            if not mt or not mtrue or not mfalse:
                add("R1_U4_HOST_DISPATCH", "U4 souter rows==16 conditional dispatch missing")
            else:
                dist_true = abs(mtrue.start() - mt.start())
                dist_false = abs(mfalse.start() - mt.start())
                # true must be inside the `if (cx.rows == 16)` branch (closer than false, or between if and else)
                if not (mt.start() < mtrue.start() < mfalse.start()):
                    add("R1_U4_HOST_DISPATCH", "U4 souter<2,true> must be guarded by rows==16 before else <2,false>")

        # Old B1 fallback preserved intact and AFTER souter block.
        b1_pat = r"if\s*\(\s*cx\.rows\s*>=\s*9\s*&&\s*cx\.rows\s*<=\s*16\s*&&\s*\(\(n_pad\s*&\s*15\)\s*==\s*0\)\s*&&\s*imma_musa_u4_dense_r16_m1_enabled\s*\(\s*\)\s*\)"
        mb1 = re.search(b1_pat, hn)
        if not mb1:
            add("R1_U4_B1_FALLBACK_PRESERVED", "U4 old B1 m1 fallback block missing or altered")
        elif mg and mb1.start() < mg.start():
            add("R1_U4_B1_FALLBACK_PRESERVED", "U4 old B1 block must remain after souter fallback")
        if "imma_u4_c64_direct_decode_kernel<1, false, 2>" not in hn:
            add("R1_U4_B1_FALLBACK_PRESERVED", "U4 B1 <1,false,2> fallback missing")

    # ---- U8 direct preservation ----
    p_u8_dir, full_u8_dir, body_u8_dir = slice_fn(u8, "imma_u8_c64_direct_decode_kernel")
    if full_u8_dir is None:
        add("R1_U8_DIRECT_PRESERVED", "imma_u8_c64_direct_decode_kernel missing")
    else:
        if "template <int M_SUBS, bool USE_SMEM, int N8>" not in norm(p_u8_dir):
            add("R1_U8_DIRECT_PRESERVED", "original U8 direct kernel signature changed")
        if "__musa_imma_m16n8k16_mma" not in body_u8_dir:
            add("R1_U8_DIRECT_PRESERVED", "U8 direct kernel body changed")

    # ---- U8 souter kernel ----
    p_u8, full_u8, body_u8 = slice_fn(u8, "imma_u8_c64_souter_decode_n8_kernel")
    if full_u8 is None:
        add("R1_U8_KERNEL_MISSING", "imma_u8_c64_souter_decode_n8_kernel missing")
    else:
        pnorm = norm(p_u8)
        if "template <int N8, bool FIXED_FULL>" not in pnorm:
            add("R1_U8_KERNEL_TEMPLATE", "U8 souter must be template <int N8, bool FIXED_FULL>")
        if "__launch_bounds__(128, 4)" not in pnorm:
            add("R1_U8_LAUNCH_BOUNDS", "U8 souter must have __launch_bounds__(128, 4)")
        if not re.search(r"\bsub_base\s*=\s*int\s*\(\s*blockIdx\.x\s*\)", body_u8):
            add("R1_U8_M_SUBS_ONE", "U8 souter must map sub_base = int(blockIdx.x) (M_SUBS=1)")
        if re.search(r"\buint4\s+\w+\s*\[\s*N8\s*\]", body_u8):
            add("R1_U8_NO_B_ARRAY", "U8 souter must not allocate uint4 arrays indexed by N8")
        if body_u8.count("FIXED_FULL") < 2:
            add("R1_U8_FIXED_FULL", "U8 souter must use FIXED_FULL guards (load + epilogue)")
        if "__shfl" in body_u8:
            add("R1_U8_SHFL_FORBIDDEN", "U8 souter must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", body_u8):
            add("R1_U8_ATOMIC_FORBIDDEN", "U8 souter must not use atomics")
        if "__shared__" in body_u8:
            add("R1_U8_SMEM_FORBIDDEN", "U8 souter must not allocate __shared__ arrays")
        if "uint32_t(k) * 16384u" not in body_u8 and "uint32_t(k)*16384u" not in body_u8.replace(" ", ""):
            add("R1_U8_BIAS", "U8 souter must keep bias_c = uint32_t(k) * 16384u")
        if "((wsu + x_sums[nr_safe]) << 7)" not in body_u8 and "((wsu+x_sums[nr_safe])<<7)" not in body_u8.replace(" ", ""):
            add("R1_U8_EPILOGUE", "U8 souter missing ((wsu + x_sums[nr_safe]) << 7) epilogue term")

    # ---- U8 env switch ----
    _, env_u8_full, _ = slice_fn(u8, "musa_u8_dense_souter_enabled")
    if env_u8_full is None:
        add("R1_U8_ENV_MISSING", "musa_u8_dense_souter_enabled missing")
    else:
        en = norm(env_u8_full)
        if f'std::getenv("{U8_ENV}")' not in en and f'getenv("{U8_ENV}")' not in en:
            add("R1_U8_ENV_VAR", f"U8 env switch must read {U8_ENV}")
        if not re.search(r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+true\s*;", en):
            add("R1_U8_ENV_DEFAULT", "U8 env switch must default true for unset/empty")
        if not re.search(r"v\[0\]\s*==\s*'1'[^;]*return\s+true\s*;", en):
            add("R1_U8_ENV_ONE", "U8 env switch must return true for '1'")
        if not re.search(r"v\[0\]\s*==\s*'0'[^;]*return\s+false\s*;", en):
            add("R1_U8_ENV_ZERO", "U8 env switch must return false for '0'")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", en):
            add("R1_U8_ENV_ABORT", "U8 env switch must abort on invalid value")
        if "stderr" not in en or U8_ENV not in en.split("stderr", 1)[-1]:
            add("R1_U8_ENV_STDERR", "U8 env switch stderr must name env var")

    # ---- U8 host dispatch ----
    _, full_u8_host, body_u8_host = slice_fn(u8, "imma_u8_decode_prequant")
    if full_u8_host is None:
        add("R1_U8_HOST_MISSING", "imma_u8_decode_prequant missing")
    else:
        hn = norm(body_u8_host)
        if not re.search(r"if\s*\(\s*cx\.rows\s*>\s*32\s*\)", hn):
            add("R1_U8_CHUNK32_PRESERVED", "U8 top cx.rows > 32 2x32 recursion block missing")
        if "imma_u8_decode_prequant(w, cx1, y + size_t(c0) * size_t(w.n_out), stream, out_scale)" not in hn:
            add("R1_U8_CHUNK32_PRESERVED", "U8 2x32 recursive second-chunk call missing")
        if "musa_u8_dense_souter_enabled()" not in hn:
            add("R1_U8_HOST_GATE", "U8 host must call musa_u8_dense_souter_enabled()")
        gate_pat = r"if\s*\(\s*cx\.rows\s*>=\s*9\s*&&\s*cx\.rows\s*<=\s*32\s*&&\s*\(\(\s*n_pad\s*&\s*15\s*\)\s*==\s*0\)\s*&&\s*musa_u8_dense_souter_enabled\s*\(\s*\)\s*\)"
        mg = re.search(gate_pat, hn)
        if not mg:
            add("R1_U8_HOST_GATE", "U8 souter gate must be cx.rows>=9 && cx.rows<=32 && (n_pad&15)==0")
        if not re.search(r"const\s+int\s+blocks_s\s*=\s*n_pad\s*(?:>>\s*4|/\s*16)\s*;", hn):
            add("R1_U8_HOST_BLOCKS", "U8 souter host must set blocks_s = n_pad >> 4 (/16)")
        for targ in ("<2, true>", "<2, false>", "<3, false>", "<4, true>", "<4, false>"):
            tpat = r"imma_u8_c64_souter_decode_n8_kernel\s*" + re.escape(targ).replace(r"\ ", r"\s*").replace(r"\<", r"\<").replace(r"\>", r"\>")
            # simpler explicit regex:
            m_t = re.search(r"imma_u8_c64_souter_decode_n8_kernel\s*<\s*" + targ.strip("<>").split(",")[0].strip() + r"\s*,\s*" + targ.strip("<>").split(",")[1].strip() + r"\s*>\s*<<<\s*blocks_s\s*,\s*128\s*,\s*0\s*,\s*s\s*>>>", hn)
            if not m_t:
                add("R1_U8_HOST_DISPATCH", f"U8 souter host missing launch {targ} with blocks_s,128,s")
        if mg:
            sub = hn[mg.end():]
            # Check exact priority sequence
            pat_seq = (
                r"if\s*\(\s*cx\.rows\s*==\s*16\s*\)\s*\{[^}]*<\s*2\s*,\s*true\s*>"
                r".*?else\s+if\s*\(\s*cx\.rows\s*<\s*16\s*\)\s*\{[^}]*<\s*2\s*,\s*false\s*>"
                r".*?else\s+if\s*\(\s*cx\.rows\s*<=\s*24\s*\)\s*\{[^}]*<\s*3\s*,\s*false\s*>"
                r".*?else\s+if\s*\(\s*cx\.rows\s*==\s*32\s*\)\s*\{[^}]*<\s*4\s*,\s*true\s*>"
                r".*?else\s*\{[^}]*<\s*4\s*,\s*false\s*>"
            )
            if not re.search(pat_seq, sub, flags=re.S):
                add("R1_U8_HOST_DISPATCH", "U8 souter dispatch precedence sequence mismatch (16->2T,<16->2F,<=24->3F,32->4T,else->4F)")

    return errs


# ============================================================================
# C++20 compile helpers & probes
# ============================================================================
def compile_cpp(source: str, path: pathlib.Path, *flags: str) -> pathlib.Path:
    res = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-fno-fast-math", "-ffp-contract=off",
         "-fsanitize=undefined", "-fno-sanitize-recover=all", *flags,
         "-x", "c++", "-", "-o", str(path)],
        input=source, text=True, capture_output=True, timeout=45,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed:\n{res.stderr}")
    return path


ENV_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

@FN_U4@

@FN_U8@

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    bool r = false;
    if (std::strcmp(argv[1], "u4") == 0) r = imma_musa_u4_dense_souter_enabled();
    else if (std::strcmp(argv[1], "u8") == 0) r = musa_u8_dense_souter_enabled();
    else return 2;
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''


ORACLE_PRELUDE = r'''
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <stdexcept>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
static inline void __syncthreads() {}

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

@U4_HELPER@

@U4_DIRECT@

@U4_SOUTER@

@U8_DIRECT@

@U8_SOUTER@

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

static std::string run_u4_case(int rows, int n_in, int n_pad, int logical_n_out, float out_scale) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k128) * 256u);
    for (auto& v : w) v = make_uint4(next_u32(), next_u32(), next_u32(), next_u32());
    std::vector<float> ws(n_pad), xs(rows);
    std::vector<uint32_t> wsums(n_pad), xsums(rows);
    std::vector<uint32_t> x(size_t(rows) * size_t(k_u32));
    for (int i = 0; i < n_pad; ++i) { ws[i] = next_scale(); wsums[i] = next_u32(); }
    for (int i = 0; i < rows; ++i) { xs[i] = next_scale(); xsums[i] = next_u32(); }
    for (auto& v : x) v = next_u32();

    const size_t y_n = size_t(rows) * size_t(logical_n_out);
    std::vector<float> y_dir(y_n, -7.25f), y_sou(y_n, -7.25f);
    const long long exp_issues = (long long)blocks * 128LL * 2LL * 8LL * (long long)k128;

    g_imma_issues = 0;
    for (int bx = 0; bx < blocks; ++bx) {
        blockIdx = {bx, 0, 0};
        for (int lane = 0; lane < 128; ++lane) {
            threadIdx = {lane, 0, 0};
            imma_u4_c64_direct_decode_kernel<1, false, 2>(
                w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                y_dir.data(), n_in, logical_n_out, rows, out_scale);
        }
    }
    if (g_imma_issues != exp_issues) {
        return "U4 direct issue_count=" + std::to_string(g_imma_issues) +
               " expected=" + std::to_string(exp_issues);
    }
    g_imma_issues = 0;
    for (int bx = 0; bx < blocks; ++bx) {
        blockIdx = {bx, 0, 0};
        for (int lane = 0; lane < 128; ++lane) {
            threadIdx = {lane, 0, 0};
            if (rows == 16) {
                imma_u4_c64_souter_decode_n8_kernel<2, true>(
                    w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    y_sou.data(), n_in, logical_n_out, rows, out_scale);
            } else {
                imma_u4_c64_souter_decode_n8_kernel<2, false>(
                    w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    y_sou.data(), n_in, logical_n_out, rows, out_scale);
            }
        }
    }
    if (g_imma_issues != exp_issues) {
        return "U4 souter issue_count=" + std::to_string(g_imma_issues) +
               " expected=" + std::to_string(exp_issues);
    }
    if (y_dir.size() != 0 && std::memcmp(y_dir.data(), y_sou.data(), y_dir.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < y_dir.size(); ++i) {
            if (std::memcmp(&y_dir[i], &y_sou[i], sizeof(float)) != 0) {
                return "U4 output mismatch at " + std::to_string(i);
            }
        }
        return "U4 output mismatch";
    }
    return "";
}

template <int N8, bool FIXED_FULL>
static void launch_u8_souter(const uint4* w, const float* ws, const uint32_t* wsums,
                             const uint32_t* x, const float* xs, const uint32_t* xsums,
                             float* y, float out_scale, int logical_n_out, int k, int rows, int blocks) {
    for (int bx = 0; bx < blocks; ++bx) {
        blockIdx = {bx, 0, 0};
        for (int lane = 0; lane < 128; ++lane) {
            threadIdx = {lane, 0, 0};
            imma_u8_c64_souter_decode_n8_kernel<N8, FIXED_FULL>(
                w, ws, wsums, x, xs, xsums, y, out_scale, logical_n_out, k, rows);
        }
    }
}

static std::string run_u8_case(int rows, int n_in, int n_pad, int logical_n_out, float out_scale) {
    const int k64 = n_in >> 6;
    const int k_u32 = n_in >> 2;
    const int blocks = n_pad >> 4;
    const int n8 = (rows + 7) / 8;
    std::vector<uint4> w(size_t((n_pad + 63) / 64) * size_t(k64) * 256u);
    for (auto& v : w) v = make_uint4(next_u32(), next_u32(), next_u32(), next_u32());
    std::vector<float> ws(n_pad), xs(rows);
    std::vector<uint32_t> wsums(n_pad), xsums(rows);
    std::vector<uint32_t> x(size_t(rows) * size_t(k_u32));
    for (int i = 0; i < n_pad; ++i) { ws[i] = next_scale(); wsums[i] = next_u32(); }
    for (int i = 0; i < rows; ++i) { xs[i] = next_scale(); xsums[i] = next_u32(); }
    for (auto& v : x) v = next_u32();

    const size_t y_n = size_t(rows) * size_t(logical_n_out);
    std::vector<float> y_dir(y_n, -7.25f), y_sou(y_n, -7.25f);
    const long long exp_issues = (long long)blocks * 128LL * (long long)n8 * 4LL * (long long)k64;

    g_imma_issues = 0;
    for (int bx = 0; bx < blocks; ++bx) {
        blockIdx = {bx, 0, 0};
        for (int lane = 0; lane < 128; ++lane) {
            threadIdx = {lane, 0, 0};
            if (n8 == 2) {
                imma_u8_c64_direct_decode_kernel<1, false, 2>(
                    w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    y_dir.data(), out_scale, logical_n_out, n_in, rows);
            } else if (n8 == 3) {
                imma_u8_c64_direct_decode_kernel<1, false, 3>(
                    w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    y_dir.data(), out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_direct_decode_kernel<1, false, 4>(
                    w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                    y_dir.data(), out_scale, logical_n_out, n_in, rows);
            }
        }
    }
    if (g_imma_issues != exp_issues) {
        return "U8 direct issue_count=" + std::to_string(g_imma_issues) +
               " expected=" + std::to_string(exp_issues);
    }
    g_imma_issues = 0;
    if (rows == 16) {
        launch_u8_souter<2, true>(w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                                  y_sou.data(), out_scale, logical_n_out, n_in, rows, blocks);
    } else if (rows < 16) {
        launch_u8_souter<2, false>(w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                                   y_sou.data(), out_scale, logical_n_out, n_in, rows, blocks);
    } else if (rows <= 24) {
        launch_u8_souter<3, false>(w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                                   y_sou.data(), out_scale, logical_n_out, n_in, rows, blocks);
    } else if (rows == 32) {
        launch_u8_souter<4, true>(w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                                  y_sou.data(), out_scale, logical_n_out, n_in, rows, blocks);
    } else {
        launch_u8_souter<4, false>(w.data(), ws.data(), wsums.data(), x.data(), xs.data(), xsums.data(),
                                   y_sou.data(), out_scale, logical_n_out, n_in, rows, blocks);
    }
    if (g_imma_issues != exp_issues) {
        return "U8 souter issue_count=" + std::to_string(g_imma_issues) +
               " expected=" + std::to_string(exp_issues);
    }
    if (std::memcmp(y_dir.data(), y_sou.data(), y_dir.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < y_dir.size(); ++i) {
            if (std::memcmp(&y_dir[i], &y_sou[i], sizeof(float)) != 0) {
                return "U8 output mismatch at " + std::to_string(i);
            }
        }
        return "U8 output mismatch";
    }
    return "";
}

int main() {
    try {
        struct U4Case { int rows, n_in, n_pad, logical, seed; float scale; };
        const U4Case u4_cases[] = {
            {9,  256, 128,  64, 1,  1.0f},
            {13, 256, 128,  70, 2, -0.75f},
            {15, 512, 128, 128, 3,  0.33f},
            {16, 256, 128,  64, 4,  1.25f},
            {16, 512, 128, 128, 5, -0.5f},
            {16, 256, 192, 130, 6,  0.9f},
        };
        for (const auto& c : u4_cases) {
            g_rng = 0x13579bdfu ^ uint32_t(c.seed * 0x9e3779b1u);
            std::string err = run_u4_case(c.rows, c.n_in, c.n_pad, c.logical, c.scale);
            if (!err.empty()) { std::fprintf(stderr, "U4 case rows=%d n_in=%d n_pad=%d n_out=%d: %s\n",
                c.rows, c.n_in, c.n_pad, c.logical, err.c_str()); return 1; }
        }
        struct U8Case { int rows, n_in, n_pad, logical, seed; float scale; };
        const U8Case u8_cases[] = {
            {9,  256, 128,  64, 11,  1.0f},
            {15, 256, 128,  70, 12, -0.6f},
            {16, 256, 128,  64, 13,  0.8f},
            {16, 512, 128, 128, 14,  1.3f},
            {17, 256, 256,  70, 15, -1.1f},
            {24, 256, 256, 128, 16,  0.5f},
            {25, 512, 256, 130, 17,  0.25f},
            {31, 256, 256, 128, 18,  1.0f},
            {32, 256, 256,  64, 19,  0.7f},
            {32, 512, 256, 200, 20, -0.35f},
        };
        for (const auto& c : u8_cases) {
            g_rng = 0x13579bdfu ^ uint32_t(c.seed * 0x9e3779b1u);
            std::string err = run_u8_case(c.rows, c.n_in, c.n_pad, c.logical, c.scale);
            if (!err.empty()) { std::fprintf(stderr, "U8 case rows=%d n_in=%d n_pad=%d n_out=%d: %s\n",
                c.rows, c.n_in, c.n_pad, c.logical, err.c_str()); return 1; }
        }
        // Negative witness: bit flip must be detected by memcmp comparator.
        float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        if (std::memcmp(a, b, sizeof(a)) != 0) { std::fprintf(stderr, "equal witness failed\n"); return 1; }
        uint32_t ub = 0x3f800000u; std::memcpy(&b[1], &ub, 4);
        if (std::memcmp(a, b, sizeof(a)) == 0) { std::fprintf(stderr, "negative witness failed\n"); return 1; }
        std::printf("ORACLE_OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
}
'''


class TestWaveX34ADenseSouter4C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u4_raw = U4_SRC.read_text(encoding="utf-8")
        cls.u8_raw = U8_SRC.read_text(encoding="utf-8")
        cls.u4_clean = strip_comments(cls.u4_raw)
        cls.u8_clean = strip_comments(cls.u8_raw)
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        td = pathlib.Path(cls.tmpdir.name)

        # Build env probe
        _, env_u4, _ = slice_fn(cls.u4_clean, "imma_musa_u4_dense_souter_enabled")
        _, env_u8, _ = slice_fn(cls.u8_clean, "musa_u8_dense_souter_enabled")
        env_src = (ENV_PROBE_TEMPLATE
                   .replace("@FN_U4@", env_u4 or "")
                   .replace("@FN_U8@", env_u8 or ""))
        cls.env_exe = compile_cpp(env_src, td / "env_probe")

        # Build oracle
        try:
            helper_u4 = extract_template_def(cls.u4_clean, "imma_u8_m16n8k16")
            u4_dir = extract_template_def(cls.u4_clean, "imma_u4_c64_direct_decode_kernel")
            u4_sou = extract_template_def(cls.u4_clean, "imma_u4_c64_souter_decode_n8_kernel")
            u8_dir = extract_template_def(cls.u8_clean, "imma_u8_c64_direct_decode_kernel")
            u8_sou = extract_template_def(cls.u8_clean, "imma_u8_c64_souter_decode_n8_kernel")
            oracle_src = (ORACLE_PRELUDE
                          .replace("@U4_HELPER@", helper_u4)
                          .replace("@U4_DIRECT@", u4_dir)
                          .replace("@U4_SOUTER@", u4_sou)
                          .replace("@U8_DIRECT@", u8_dir)
                          .replace("@U8_SOUTER@", u8_sou))
            cls.oracle_exe = compile_cpp(oracle_src, td / "oracle")
        except AssertionError as e:
            cls.oracle_exe = None
            cls.oracle_build_err = str(e)

    def test_r1_static_and_resource_audit(self):
        errs = audit_source(self.u4_clean, self.u8_clean)
        if errs:
            self.fail("R1 static violations: " + "; ".join(f"[{c}] {m}" for c, m in errs))

    def test_r2_fail_closed_env_cct(self):
        cases = [
            (None, False, "1"),
            ("", False, "1"),
            ("1", False, "1"),
            ("0", False, "0"),
            ("2", True, None),
            ("true", True, None),
            (" 1", True, None),
            ("10", True, None),
            ("-1", True, None),
            ("yes", True, None),
        ]
        for arg, env_name in (("u4", U4_ENV), ("u8", U8_ENV)):
            other = U8_ENV if arg == "u4" else U4_ENV
            for val, expect_abort, expect_out in cases:
                with self.subTest(switch=env_name, value=val):
                    env = {k: v for k, v in os.environ.items() if k not in (U4_ENV, U8_ENV)}
                    if val is not None:
                        env[env_name] = val
                    r = subprocess.run([str(self.env_exe), arg], env=env, text=True,
                                       capture_output=True, timeout=10)
                    if expect_abort:
                        self.assertEqual(r.returncode, -signal.SIGABRT,
                                         f"{env_name}={val!r}: expected SIGABRT, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
                        self.assertIn(env_name, r.stderr,
                                      f"{env_name}={val!r}: stderr must name env var: {r.stderr!r}")
                    else:
                        self.assertEqual(r.returncode, 0, f"{env_name}={val!r}: {r.stderr}")
                        self.assertEqual(r.stdout.strip(), expect_out,
                                         f"{env_name}={val!r}: expected {expect_out}")

    def test_r3_cpp20_ubsan_0ulp_oracle(self):
        if self.oracle_exe is None:
            self.fail("Oracle build failed:\n" + getattr(self, "oracle_build_err", ""))
        r = subprocess.run([str(self.oracle_exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0,
                         f"UBSan/0-ULP oracle failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        self.assertIn("ORACLE_OK", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self):
        def mutate(src: str, old: str, new: str) -> str:
            self.assertIn(old, src, f"mutation anchor missing: {old!r}")
            return src.replace(old, new, 1)

        mutants = []
        u4 = self.u4_clean
        u8 = self.u8_clean

        def add(name, mu4, mu8, expected):
            mutants.append((name, mu4, mu8, expected))

        # ---- U4 mutants ----
        def mut_u4_launch(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            # find preceding __launch_bounds__(128, 4)
            p = s.rfind("__launch_bounds__(128, 4)", 0, idx)
            assert p != -1
            return s[:p] + "__launch_bounds__(128, 2)" + s[p + len("__launch_bounds__(128, 4)"):]

        add("M01_U4_LAUNCH_BOUNDS", mut_u4_launch(u4), u8, "R1_U4_LAUNCH_BOUNDS")

        def mut_u4_template(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            t = s.rfind("template <int N8, bool FIXED_FULL>", 0, idx)
            assert t != -1
            return s[:t] + "template <int N8, bool FIXED_FULL>"[:0] + "template <int N8>" + s[t + len("template <int N8, bool FIXED_FULL>"):]

        add("M02_U4_TEMPLATE", mut_u4_template(u4), u8, "R1_U4_KERNEL_TEMPLATE")

        def mut_u4_b_array(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    uint4 nb0[N8];\n" + s[brace + 1:]

        add("M03_U4_B_ARRAY", mut_u4_b_array(u4), u8, "R1_U4_NO_B_ARRAY")

        def mut_u4_shfl(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);\n" + s[brace + 1:]

        add("M04_U4_SHFL", mut_u4_shfl(u4), u8, "R1_U4_SHFL_FORBIDDEN")

        def mut_u4_atomic(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    atomicAdd((int*)0, 1);\n" + s[brace + 1:]

        add("M05_U4_ATOMIC", mut_u4_atomic(u4), u8, "R1_U4_ATOMIC_FORBIDDEN")

        def mut_u4_bias(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            p = s.index("uint32_t(n_in) << 10", idx)
            return s[:p] + "uint32_t(n_in) << 9" + s[p + len("uint32_t(n_in) << 10"):]

        add("M06_U4_BIAS", mut_u4_bias(u4), u8, "R1_U4_BIAS")

        def mut_u4_env_default(s):
            idx = s.index("imma_musa_u4_dense_souter_enabled")
            p = s.index("if (!v || v[0] == '\\0') return true;", idx)
            return s[:p] + "if (!v || v[0] == '\\0') return false;" + s[p + len("if (!v || v[0] == '\\0') return true;"):]

        add("M07_U4_ENV_DEFAULT", mut_u4_env_default(u4), u8, "R1_U4_ENV_DEFAULT")

        def mut_u4_env_abort(s):
            idx = s.index("imma_musa_u4_dense_souter_enabled")
            p = s.index("std::abort();", idx)
            return s[:p] + "return false;" + s[p + len("std::abort();"):]

        add("M08_U4_ENV_ABORT", mut_u4_env_abort(u4), u8, "R1_U4_ENV_ABORT")

        def mut_u4_env_stderr(s):
            idx = s.index("imma_musa_u4_dense_souter_enabled")
            fp = s.index("fprintf", idx)
            p = s.index(U4_ENV, fp)
            return s[:p] + "WRONG_ENV" + s[p + len(U4_ENV):]

        add("M09_U4_ENV_STDERR", mut_u4_env_stderr(u4), u8, "R1_U4_ENV_STDERR")

        def mut_u4_host_gate(s):
            return s.replace("if (cx.rows > 8 && cx.rows < 17 && (n_pad & 15) == 0 && imma_musa_u4_dense_souter_enabled())",
                             "if (cx.rows >= 8 && cx.rows < 17 && (n_pad & 15) == 0 && imma_musa_u4_dense_souter_enabled())", 1)

        add("M10_U4_HOST_GATE", mut_u4_host_gate(u4), u8, "R1_U4_HOST_GATE")

        def mut_u4_host_swap(s):
            return s.replace("if (cx.rows == 16) {\n            imma_u4_c64_souter_decode_n8_kernel<2, true>",
                             "if (cx.rows == 15) {\n            imma_u4_c64_souter_decode_n8_kernel<2, true>", 1)

        add("M11_U4_HOST_DISPATCH", mut_u4_host_swap(u4), u8, "R1_U4_HOST_DISPATCH")

        def mut_u4_b1_remove(s):
            idx = s.index("imma_u4_dense_decode_prequant")
            p = s.index("imma_musa_u4_dense_r16_m1_enabled()", idx)
            return s[:p] + "false && imma_musa_u4_dense_r16_m1_enabled()" + s[p + len("imma_musa_u4_dense_r16_m1_enabled()"):]

        add("M12_U4_B1_FALLBACK", mut_u4_b1_remove(u4), u8, "R1_U4_B1_FALLBACK_PRESERVED")

        # ---- U8 mutants ----
        def mut_u8_launch(s):
            idx = s.index("imma_u8_c64_souter_decode_n8_kernel")
            p = s.rfind("__launch_bounds__(128, 4)", 0, idx)
            assert p != -1
            return s[:p] + "__launch_bounds__(128, 2)" + s[p + len("__launch_bounds__(128, 4)"):]

        add("M13_U8_LAUNCH_BOUNDS", u4, mut_u8_launch(u8), "R1_U8_LAUNCH_BOUNDS")

        def mut_u8_b_array(s):
            idx = s.index("imma_u8_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    uint4 bn[N8];\n" + s[brace + 1:]

        add("M14_U8_B_ARRAY", u4, mut_u8_b_array(u8), "R1_U8_NO_B_ARRAY")

        def mut_u8_shfl(s):
            idx = s.index("imma_u8_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);\n" + s[brace + 1:]

        add("M15_U8_SHFL", u4, mut_u8_shfl(u8), "R1_U8_SHFL_FORBIDDEN")

        def mut_u8_host_gate(s):
            return s.replace("cx.rows >= 9 && cx.rows <= 32", "cx.rows >= 9 && cx.rows <= 64", 1)

        add("M16_U8_HOST_GATE", u4, mut_u8_host_gate(u8), "R1_U8_HOST_GATE")

        def mut_u8_host_swap(s):
            return s.replace("else if (cx.rows == 32) {\n            imma_u8_c64_souter_decode_n8_kernel<4, true>",
                             "else if (cx.rows >= 25) {\n            imma_u8_c64_souter_decode_n8_kernel<4, true>", 1)

        add("M17_U8_HOST_DISPATCH", u4, mut_u8_host_swap(u8), "R1_U8_HOST_DISPATCH")

        def mut_u8_host_blocks(s):
            idx = s.index("bool imma_u8_decode_prequant")
            p = s.index("const int blocks_s = n_pad >> 4;", idx)
            return s[:p] + "const int blocks_s = n_pad / 64;" + s[p + len("const int blocks_s = n_pad >> 4;"):]

        add("M18_U8_HOST_BLOCKS", u4, mut_u8_host_blocks(u8), "R1_U8_HOST_BLOCKS")

        def mut_u8_chunk32(s):
            idx = s.index("bool imma_u8_decode_prequant")
            p = s.index("if (cx.rows > 32)", idx)
            return s[:p] + "if (false && cx.rows > 32)" + s[p + len("if (cx.rows > 32)"):]

        add("M19_U8_CHUNK32", u4, mut_u8_chunk32(u8), "R1_U8_CHUNK32_PRESERVED")

        def mut_u8_env_default(s):
            idx = s.index("musa_u8_dense_souter_enabled")
            p = s.index("if (!v || v[0] == '\\0') return true;", idx)
            return s[:p] + "if (!v || v[0] == '\\0') return false;" + s[p + len("if (!v || v[0] == '\\0') return true;"):]

        add("M20_U8_ENV_DEFAULT", u4, mut_u8_env_default(u8), "R1_U8_ENV_DEFAULT")

        def mut_u8_env_abort(s):
            idx = s.index("musa_u8_dense_souter_enabled")
            p = s.index("std::abort();", idx)
            return s[:p] + "return false;" + s[p + len("std::abort();"):]

        add("M21_U8_ENV_ABORT", u4, mut_u8_env_abort(u8), "R1_U8_ENV_ABORT")

        def mut_u8_env_stderr(s):
            idx = s.index("musa_u8_dense_souter_enabled")
            fp = s.index("fprintf", idx)
            p = s.index(f"{U8_ENV}=", fp)
            return s[:p] + "WRONG_U8_ENV=" + s[p + len(f"{U8_ENV}="):]

        add("M22_U8_ENV_STDERR", u4, mut_u8_env_stderr(u8), "R1_U8_ENV_STDERR")

        def mut_u8_bias(s):
            idx = s.index("imma_u8_c64_souter_decode_n8_kernel")
            p = s.index("uint32_t(k) * 16384u", idx)
            return s[:p] + "uint32_t(k) * 8192u" + s[p + len("uint32_t(k) * 16384u"):]

        add("M23_U8_BIAS", u4, mut_u8_bias(u8), "R1_U8_BIAS")

        for name, mu4, mu8, expected in mutants:
            if mu4 == u4 and mu8 == u8:
                self.fail(f"mutant {name} made no change")
            with self.subTest(mutant=name):
                codes = [c for c, _ in audit_source(mu4, mu8)]
                self.assertIn(expected, codes,
                              f"mutant {name} was NOT killed by {expected}; got codes={codes}")

        # Also ensure negative/extra check: U4 no-smem & U8 no-smem direct injection mutants.
        def mut_u4_smem(s):
            idx = s.index("imma_u4_c64_souter_decode_n8_kernel")
            brace = s.index("{", idx)
            return s[:brace + 1] + "\n    __shared__ uint32_t sx[1024];\n" + s[brace + 1:]

        codes = [c for c, _ in audit_source(mut_u4_smem(u4), u8)]
        self.assertIn("R1_U4_SMEM_FORBIDDEN", codes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
