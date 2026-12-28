#!/usr/bin/env python3
"""Wave X40-2c independent adversarial QA: U4 dense rows in [3..8] 4-Cluster s-outer<1> cliff fix.

Ordered requirement list (N=5) & Constrained Combinatorial Testing (CCT) with Algorithm G axes:
  R1_STATIC_AND_LOCKS
      Static contract audit of imma_musa_u4_dense_r8_souter_mode(),
      imma_u4_try_r8_souter_dispatch(), imma_u4_c64_souter_decode_n8_kernel<N8, FIXED_FULL>
      (0-__shfl, 0-barrier, 0-atomic, 0-SMEM, __launch_bounds__(128,4), static_assert 1..4),
      host dispatch placement BEFORE dense_256cta_on & AFTER w.is_u3, and preservation of
      existing X38 (pos_smemb < pos_old inside imma_u4_dense_decode_prequant) and X34A
      (souter<2,true/false> before B1 fallback) static locks.
  R2_ENV_CCT
      Live-extracted C++20 UBSan subprocess probe for imma_musa_u4_dense_r8_souter_mode():
      valid inputs {unset, "", "1", "0", "2"} crossed with sibling env-isolation axes +
      in-process static-const cache immutability under post-init setenv() mutation +
      20 malformed values asserting SIGABRT and stderr mentioning HERD_MUSA_U4_DENSE_R8_SOUTER.
  R3_KERNEL_0ULP_AND_OOB
      Live-extracted C++20 UBSan 128-fiber ucontext hardware-level m16n8k16 oracle on
      imma_u4_c64_souter_decode_n8_kernel<1, true/false> across 3 adversarial schedules
      (Forward / Reverse / Shuffle):
        - Bit-exact (0-ULP memcmp) vs pure scalar signed U4xU8 formula using independent
          Contig64 nibble packing (imma_u4_experts.hpp spec) + cross-schedule determinism +
          rows==8 <1,true> vs <1,false> bit-exact parity;
        - Covers rows {3,4,5,6,7,8} x n_in {128,256,2048,4096,8192} x
          logical_n_out/n_pad {(64,64), (50,64), (100,128), (8192,8192) slice, (8180,8192) slice,
          (12288,12288) slice, (12270,12288) slice} x extreme out_scale {0.0, -2.25, 1e-3} x
          adversarial nibble/x patterns (all-0, all-15, all-0x80, all-0xFF, alt-0/15, |sdot|>2^24);
        - Asserts exact IMMA issue count and inactive B-lane 0x80808080u neutrality;
        - Hardware mprotect(PROT_NONE) guard pages on all 7 buffers (including forced 4B-aligned
          x_u32 with addr%16==4, plus positive SIGSEGV witness proving guard pages actively trap).
  R4_HOST_DISPATCH_CCT
      Live-extracted C++20 UBSan host-dispatch harness for imma_u4_dense_decode_prequant +
      imma_u4_try_r8_souter_dispatch + live sibling toggles (souter / smemb / 256cta_r16 / mode)
      auditing exact kernel/template/grid/block/smem=0/stream + all 11 souter arguments across
      mode {unset(1), 0, 1, 2} x sibling env {256CTA, 128CTA, SOUTER, SMEMB} x
      rows {0,1,2,3,4,5,6,7,8,9,16,17,33} x n_pad {0,-64,48,64,2048,4096,4112,4160,8192,12288,16384,248320} x
      split logical n_out vs n_out_padded x n_in {192,512,768,2048} x 4B/16B x_u32 alignment x
      {is_u3, asym_group!=0, null pointers, n_in mismatch, n_pad<n_out}.
  R5_MUTATION_KILL
      16 single-fault static mutants (killed by exact rule ID) + 11 live-compiled single-fault
      dynamic mutants (mode=1 leaking n_pad=4096, rows=2 hijack, N8=2 typo, wrong grid,
      logical_n_out=n_pad typo, hardcoded out_scale=1.0f, nonzero SMEM=256, uncached env,
      rows=7 dispatched to <1,true> trapping SIGSEGV on guard pages, dropped row<logical_n_out
      trapping SIGSEGV, dropped bias_k failing 0-ULP oracle).
"""

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"

ENV_R8 = "HERD_MUSA_U4_DENSE_R8_SOUTER"
ENV_SOUTER = "HERD_MUSA_U4_DENSE_SOUTER"
ENV_SMEMB = "HERD_MUSA_U4_DENSE_SOUTER_SMEMB"
ENV_256CTA = "HERD_MUSA_DENSE_256CTA"
ENV_256CTA_R16 = "HERD_MUSA_DENSE_256CTA_R16"
ENV_128CTA = "HERD_MUSA_DENSE_128CTA"


# ============================================================================
# Comment-aware C++/HIP source slicing & helpers
# ============================================================================
def strip_comments(src: str) -> str:
    out: List[str] = []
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


def find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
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
        elif in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def slice_fn(src: str, name: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Slice function definition (prefix_before_name, full_fn, body) skipping forward decls/calls."""
    pos = 0
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    while True:
        m = pat.search(src, pos)
        if not m:
            return None, None, None
        # Skip calls preceded by '.', '->', '::', 'return', 'if', '(' etc.
        paren_end = find_matching(src, m.end() - 1, "(", ")")
        if paren_end == -1:
            return None, None, None
        after = src[paren_end + 1 :]
        hm = re.match(r"\s*(?:const\s+)?(?:noexcept\s*)?\{", after)
        if not hm:
            pos = m.end()
            continue
        brace = paren_end + 1 + hm.end() - 1
        end = find_matching(src, brace, "{", "}")
        if end == -1:
            return None, None, None
        # Walk backward to start of function declaration (including template<...>, __global__, static inline, etc.)
        line_start = src.rfind("\n", 0, m.start())
        decl_start = 0 if line_start == -1 else line_start + 1
        # Check up to 3 previous non-empty lines for template / __global__ / return type.
        cur = decl_start
        for _ in range(4):
            prev_nl = src.rfind("\n", 0, max(0, cur - 1))
            prev_start = 0 if prev_nl == -1 else prev_nl + 1
            prev_line = src[prev_start:cur].strip()
            if not prev_line:
                break
            if re.match(
                r"^(?:template\s*<|__global__|__device__|__forceinline__|__launch_bounds__|static\b|inline\b|bool\b|int\b|void\b)",
                prev_line,
            ):
                cur = prev_start
            else:
                break
        prefix = src[cur : m.start()]
        full = src[cur : end + 1]
        body = src[brace + 1 : end]
        return prefix, full, body


def rewrite_launches_to_stubs(src: str) -> str:
    """Rewrite CUDA/HIP `name[<tmpl>]<<<grid, block[, smem, st]>>>(args)` into `stub_record_launch(...)`.

    Scans backward from each `<<<` anchor to capture only the immediately preceding optional
    `<...>` template argument list and kernel identifier, preventing greedy matches across
    unrelated `<` / `<=` comparison operators.
    """
    out: List[str] = []
    out_pos = 0
    search_pos = 0
    n = len(src)
    ident_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
    while search_pos < n:
        lt3 = src.find("<<<", search_pos)
        if lt3 == -1:
            out.append(src[out_pos:])
            break
        p = lt3 - 1
        while p >= out_pos and src[p].isspace():
            p -= 1
        tmpl = ""
        if p >= out_pos and src[p] == ">":
            depth = 1
            q = p - 1
            while q >= out_pos and depth > 0:
                ch = src[q]
                if ch == ">":
                    depth += 1
                elif ch == "<":
                    depth -= 1
                q -= 1
            if depth != 0:
                search_pos = lt3 + 3
                continue
            tmpl_start = q + 1
            tmpl = src[tmpl_start : p + 1]
            p = tmpl_start - 1
            while p >= out_pos and src[p].isspace():
                p -= 1
        id_end = p + 1
        while p >= out_pos and src[p] in ident_chars:
            p -= 1
        id_start = p + 1
        kname = src[id_start:id_end]
        if not kname or not (kname[0].isalpha() or kname[0] == "_"):
            search_pos = lt3 + 3
            continue

        cfg_end = src.find(">>>", lt3 + 3)
        if cfg_end == -1:
            out.append(src[out_pos:])
            break
        cfg = src[lt3 + 3 : cfg_end].strip()
        j = cfg_end + 3
        while j < n and src[j].isspace():
            j += 1
        if j >= n or src[j] != "(":
            search_pos = cfg_end + 3
            continue
        arg_end = find_matching(src, j, "(", ")")
        if arg_end == -1:
            out.append(src[out_pos:])
            break
        args = src[j + 1 : arg_end].strip()

        cfg_parts = split_top_level_commas(cfg)
        grid_expr = cfg_parts[0] if len(cfg_parts) > 0 else "0"
        blk_expr = cfg_parts[1] if len(cfg_parts) > 1 else "0"
        smem_expr = cfg_parts[2] if len(cfg_parts) > 2 else "0"
        stream_expr = cfg_parts[3] if len(cfg_parts) > 3 else "nullptr"
        tmpl_clean = re.sub(r"\s+", "", tmpl)

        out.append(src[out_pos:id_start])
        if kname == "imma_u4_c64_souter_decode_n8_kernel":
            out.append(
                f'stub_record_souter_launch("{kname}", "{tmpl_clean}", '
                f"to_dim3({grid_expr}), to_dim3({blk_expr}), "
                f"size_t({smem_expr}), static_cast<const void*>({stream_expr}), {args})"
            )
        else:
            out.append(
                f'stub_record_launch("{kname}", "{tmpl_clean}", '
                f"to_dim3({grid_expr}), to_dim3({blk_expr}), "
                f"size_t({smem_expr}), static_cast<const void*>({stream_expr}), "
                f"stub_sink_args({args}))"
            )
        out_pos = arg_end + 1
        search_pos = out_pos
    return "".join(out)


def split_top_level_commas(expr: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in expr:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def compile_cpp(cpp_code: str, out_bin: pathlib.Path, extra_flags: Optional[List[str]] = None) -> None:
    src_path = out_bin.with_suffix(".cpp")
    src_path.write_text(cpp_code, encoding="utf-8")
    cmd = [
        "c++",
        "-std=c++20",
        "-O1",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        "-Wno-unused-parameter",
        "-Wno-unused-variable",
        str(src_path),
        "-o",
        str(out_bin),
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"C++20 compilation failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def is_sigabrt(rc: int) -> bool:
    return rc == -signal.SIGABRT or rc == (128 + signal.SIGABRT)


def is_sigsegv(rc: int) -> bool:
    return rc == -signal.SIGSEGV or rc == (128 + signal.SIGSEGV)


# ============================================================================
# R1: Static contract & existing X38 / X34A lock auditor
# ============================================================================
def audit_static(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # 1. Mode switch imma_musa_u4_dense_r8_souter_mode()
    _, mode_full, mode_body = slice_fn(clean, "imma_musa_u4_dense_r8_souter_mode")
    if mode_full is None or mode_body is None:
        add("R1_ENV_MISSING", "missing imma_musa_u4_dense_r8_souter_mode()")
    else:
        if f'"{ENV_R8}"' not in mode_body:
            add("R1_ENV_VAR", f"imma_musa_u4_dense_r8_souter_mode missing getenv({ENV_R8})")
        if not re.search(r"static\s+const\s+int\b", mode_body):
            add("R1_ENV_CACHE", "imma_musa_u4_dense_r8_souter_mode must cache via static const int")
        if not re.search(r"if\s*\(\s*!\s*v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\)\s*return\s+1\s*;", mode_body):
            add("R1_ENV_DEFAULT", "unset/empty must return 1")
        if not re.search(r"if\s*\(\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+1\s*;", mode_body):
            add("R1_ENV_ONE", "'1' must return 1")
        if not re.search(r"if\s*\(\s*v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+0\s*;", mode_body):
            add("R1_ENV_ZERO", "'0' must return 0")
        if not re.search(r"if\s*\(\s*v\[0\]\s*==\s*'2'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+2\s*;", mode_body):
            add("R1_ENV_TWO", "'2' must return 2")
        if "abort" not in mode_body:
            add("R1_ENV_ABORT", "invalid value must call std::abort()")
        if "stderr" not in mode_body or ENV_R8 not in mode_body.split("stderr", 1)[-1]:
            add("R1_ENV_STDERR", f"stderr diagnostic must name {ENV_R8}")

    # 2. Helper imma_u4_try_r8_souter_dispatch(...)
    _, helper_full, helper_body = slice_fn(clean, "imma_u4_try_r8_souter_dispatch")
    if helper_full is None or helper_body is None:
        add("R1_HELPER_MISSING", "missing imma_u4_try_r8_souter_dispatch()")
    else:
        if "imma_musa_u4_dense_r8_souter_mode()" not in helper_body:
            add("R1_HELPER_MODE", "helper must query imma_musa_u4_dense_r8_souter_mode()")
        if not re.search(r"cx\.rows\s*<\s*3|cx\.rows\s*>=\s*3", helper_body) or not re.search(
            r"cx\.rows\s*>\s*8|cx\.rows\s*<=\s*8", helper_body
        ):
            add("R1_HELPER_ROWS", "helper must gate cx.rows in [3..8]")
        if not re.search(r"n_pad\s*&\s*15", helper_body):
            add("R1_HELPER_NPAD16", "helper must gate (n_pad & 15) == 0")
        if not re.search(r"n_in\s*&\s*127", helper_body):
            add("R1_HELPER_NIN128", "helper must gate (n_in & 127) == 0")
        if not re.search(r"mode\s*==\s*1\s*&&\s*n_pad\s*<=\s*4096|mode\s*==\s*2\s*\|\|\s*n_pad\s*>\s*4096", helper_body):
            add("R1_HELPER_MODE1_GATE", "helper must restrict mode==1 to n_pad > 4096")
        if not re.search(r"n_pad\s*<\s*64|n_pad\s*>=\s*64", helper_body):
            add("R1_HELPER_MODE2_GATE", "helper must gate mode==2 to n_pad >= 64")
        if not re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*1\s*,\s*true\s*>\s*<<<", helper_body):
            add("R1_HELPER_LAUNCH_TRUE", "helper must launch imma_u4_c64_souter_decode_n8_kernel<1, true>")
        if not re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*1\s*,\s*false\s*>\s*<<<", helper_body):
            add("R1_HELPER_LAUNCH_FALSE", "helper must launch imma_u4_c64_souter_decode_n8_kernel<1, false>")
        if re.search(r"imma_u4_c64_souter_decode_n8_kernel\s*<\s*[^1\s]", helper_body):
            add("R1_HELPER_WRONG_N8", "helper must only instantiate N8=1, never N8!=1")
        if not re.search(r"n_pad\s*>>\s*4|n_pad\s*/\s*16", helper_body):
            add("R1_HELPER_GRID", "helper must compute blocks = n_pad >> 4")
        if not re.search(r"<<<[^,>]+,\s*128\s*,", helper_body):
            add("R1_HELPER_THREADS", "helper must launch 128 threads/CTA")

    # 3. Kernel imma_u4_c64_souter_decode_n8_kernel invariants
    _, kern_full, kern_body = slice_fn(clean, "imma_u4_c64_souter_decode_n8_kernel")
    if kern_full is None or kern_body is None:
        add("R1_KERNEL_MISSING", "missing imma_u4_c64_souter_decode_n8_kernel")
    else:
        if not re.search(r"template\s*<\s*int\s+N8\s*,\s*bool\s+FIXED_FULL\s*>", kern_full):
            add("R1_KERNEL_TMPL", "kernel must be template <int N8, bool FIXED_FULL>")
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", kern_full):
            add("R1_KERNEL_BOUNDS", "kernel must specify __launch_bounds__(128, 4)")
        if not re.search(r"static_assert\s*\(\s*N8\s*>=\s*1\s*&&\s*N8\s*<=\s*4", kern_body):
            add("R1_KERNEL_STATIC_ASSERT", "kernel must preserve static_assert(N8 >= 1 && N8 <= 4)")
        if "__shfl" in kern_body:
            add("R1_KERNEL_NO_SHFL", "kernel must have zero __shfl*")
        if "__syncthreads" in kern_body:
            add("R1_KERNEL_NO_BARRIER", "kernel must have zero __syncthreads() barriers")
        if re.search(r"\batomic[A-Z]", kern_body):
            add("R1_KERNEL_NO_ATOMIC", "kernel must have zero atomics")
        if "__shared__" in kern_body:
            add("R1_KERNEL_NO_SMEM", "kernel must have zero __shared__ memory")
        if len(re.findall(r"\bimma_u8_m16n8k16\s*\(", kern_body)) != 8:
            add("R1_KERNEL_IMMA_CNT", "kernel must issue exactly 8 imma_u8_m16n8k16 per kt/nb")
        if "0x80808080u" not in kern_body:
            add("R1_KERNEL_NEUTRAL_B", "kernel must initialize inactive B to 0x80808080u")
        if not re.search(r"uint32_t\s*\(\s*n_in\s*\)\s*<<\s*10", kern_body):
            add("R1_KERNEL_BIAS", "kernel must preserve bias_k = uint32_t(n_in) << 10")

    # 4. Host dispatch placement & X38 / X34A lock preservation inside imma_u4_dense_decode_prequant
    _, host_full, host_body = slice_fn(clean, "imma_u4_dense_decode_prequant")
    if host_full is None or host_body is None:
        add("R1_HOST_MISSING", "missing imma_u4_dense_decode_prequant")
    else:
        pos_helper_def = clean.find("imma_u4_try_r8_souter_dispatch(")
        pos_host_def = clean.find("bool imma_u4_dense_decode_prequant(")
        if pos_helper_def != -1 and pos_host_def != -1 and not (pos_helper_def < pos_host_def):
            add("R1_HELPER_BEFORE_HOST", "imma_u4_try_r8_souter_dispatch must be defined before imma_u4_dense_decode_prequant")

        pos_call = host_body.find("imma_u4_try_r8_souter_dispatch(")
        pos_u3 = host_body.find("if (w.is_u3)")
        pos_256 = host_body.find("dense_256cta_on")
        if pos_call == -1:
            add("R1_HOST_NO_CALL", "imma_u4_dense_decode_prequant does not call imma_u4_try_r8_souter_dispatch")
        else:
            if pos_u3 != -1 and pos_call < pos_u3:
                add("R1_HOST_AFTER_U3", "r8 souter dispatch must appear AFTER w.is_u3 block")
            if pos_256 == -1 or pos_call > pos_256:
                add("R1_HOST_BEFORE_256CTA", "r8 souter dispatch must appear BEFORE dense_256cta_on")

        # X38 lock: pos_smemb < pos_old inside imma_u4_dense_decode_prequant
        pos_smemb = host_body.find("imma_u4_c64_souter_smemb_decode_n8_kernel")
        pos_souter = host_body.find("imma_u4_c64_souter_decode_n8_kernel")
        if pos_smemb == -1 or pos_souter == -1 or not (pos_smemb < pos_souter):
            add(
                "R1_X38_ORDER_LOCK",
                "X38 lock broken: souter_smemb must precede souter_decode_n8_kernel inside imma_u4_dense_decode_prequant",
            )

        # X34A lock: souter<2, true/false> preserved and precedes B1 fallback
        pos_s2_t = host_body.find("imma_u4_c64_souter_decode_n8_kernel<2, true>")
        pos_s2_f = host_body.find("imma_u4_c64_souter_decode_n8_kernel<2, false>")
        pos_b1 = host_body.find("imma_musa_u4_dense_r16_m1_enabled")
        if pos_s2_t == -1 or pos_s2_f == -1 or pos_b1 == -1 or not (pos_s2_t < pos_b1 and pos_s2_f < pos_b1):
            add("R1_X34A_LOCK", "X34A lock broken: souter<2, true/false> must precede r16_m1 B1 fallback")

    return errs


# ============================================================================
# C++20 Harness Builders (R2 Env, R3 128-Fiber Oracle + Guard Pages, R4 Host Dispatch)
# ============================================================================
ENV_PROBE_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>

{mode_fn}

int main() {{
    const int m1 = imma_musa_u4_dense_r8_souter_mode();
    // Mutate env to an invalid value after first read: static const int cache MUST ignore it.
    setenv("HERD_MUSA_U4_DENSE_R8_SOUTER", "MUTATED_AFTER_INIT", 1);
    const int m2 = imma_musa_u4_dense_r8_souter_mode();
    std::printf("MODE=%d CACHED=%d\n", m1, m2);
    return 0;
}}
"""


FIBER_ORACLE_PRELUDE = r"""
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)

struct dim3 { int x, y, z; };
struct uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}

static dim3 blockIdx{0, 0, 0};
static dim3 threadIdx{0, 0, 0};

// Collective 128-fiber ucontext CTA runtime with exact hardware m16n8k16 semantics.
struct CtaRuntime {
    static constexpr int kFib = 128;
    static constexpr size_t kStackSz = 128 * 1024;

    ucontext_t sched_ctx{};
    ucontext_t fib_ctx[kFib]{};
    char* stacks[kFib]{};
    int state[kFib]{}; // 0=ready, 1=barrier, 2=done
    int cur_lane = 0;
    bool stacks_ready = false;

    // Ping-pong collective IMMA operand staging + inactive-row neutrality audit
    uint32_t imma_a[2][64]{};
    uint32_t imma_b[2][32]{};
    int imma_step[kFib]{};
    uint64_t total_imma_issues = 0;
    int active_rows_audit = 8;
    bool audit_inactive_b = false;
    bool saw_bad_inactive_b = false;
    uint32_t bad_inactive_b_val = 0;
    int bad_inactive_b_row = -1;

    std::function<void()> body;
    static CtaRuntime* g;

    void ensure_stacks() {
        if (stacks_ready) return;
        for (int i = 0; i < kFib; ++i) {
            void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) { std::perror("mmap"); std::abort(); }
            stacks[i] = static_cast<char*>(p);
        }
        stacks_ready = true;
    }

    static void trampoline() {
        const int lane = g->cur_lane;
        g->body();
        g->state[lane] = 2;
        swapcontext(&g->fib_ctx[lane], &g->sched_ctx);
        std::abort();
    }

    void barrier() {
        const int lane = cur_lane;
        state[lane] = 1;
        swapcontext(&fib_ctx[lane], &sched_ctx);
    }

    void run(int bx, int sched_mode, std::function<void()> fn) {
        ensure_stacks();
        body = std::move(fn);
        g = this;
        blockIdx = dim3{bx, 0, 0};
        for (int i = 0; i < kFib; ++i) {
            state[i] = 0;
            imma_step[i] = 0;
            if (getcontext(&fib_ctx[i]) != 0) { std::perror("getcontext"); std::abort(); }
            fib_ctx[i].uc_stack.ss_sp = stacks[i];
            fib_ctx[i].uc_stack.ss_size = kStackSz;
            fib_ctx[i].uc_link = &sched_ctx;
            makecontext(&fib_ctx[i], trampoline, 0);
        }
        int phase = 0;
        long long swaps = 0;
        while (true) {
            int ready = 0, barr = 0, done = 0;
            for (int i = 0; i < kFib; ++i) {
                if (state[i] == 0) ++ready;
                else if (state[i] == 1) ++barr;
                else ++done;
            }
            if (done == kFib) break;
            if (++swaps > 40000000LL) {
                std::fprintf(stderr, "FATAL: fiber deadlock\n");
                std::abort();
            }
            if (ready == 0) {
                if (barr == kFib) {
                    for (int i = 0; i < kFib; ++i) state[i] = 0;
                    ++phase;
                    continue;
                }
                std::fprintf(stderr, "FATAL: divergent barrier (%d arrived, %d done)\n", barr, done);
                std::abort();
            }
            int pick = -1;
            if (sched_mode == 0) {
                for (int i = 0; i < kFib; ++i) if (state[i] == 0) { pick = i; break; }
            } else if (sched_mode == 1) {
                for (int i = kFib - 1; i >= 0; --i) if (state[i] == 0) { pick = i; break; }
            } else {
                const int start = (phase * 41 + 17) & 127;
                for (int k = 0; k < kFib; ++k) {
                    const int idx = (start + k * 53) & 127;
                    if (state[idx] == 0) { pick = idx; break; }
                }
            }
            if (pick < 0) std::abort();
            cur_lane = pick;
            threadIdx = dim3{pick, 0, 0};
            swapcontext(&sched_ctx, &fib_ctx[pick]);
        }
        g = nullptr;
    }
};
CtaRuntime* CtaRuntime::g = nullptr;

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b) {
    uint32_t s = 0;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}

static inline void __musa_imma_m16n8k16_mma(int32_t* acc_ptr, const int32_t* a_ptr, const int32_t* b_ptr,
                                            int32_t*, int, int, int, bool, int, int) {
    CtaRuntime* rt = CtaRuntime::g;
    const int lane = threadIdx.x;
    const int slot = rt->imma_step[lane] & 1;
    rt->imma_step[lane] += 1;
    rt->total_imma_issues += 1;
    if (lane < 64) rt->imma_a[slot][lane] = static_cast<uint32_t>(*a_ptr);
    if (lane < 32) {
        const uint32_t bv = static_cast<uint32_t>(*b_ptr);
        rt->imma_b[slot][lane] = bv;
        if (rt->audit_inactive_b) {
            const int b_row = lane >> 2;
            if (b_row >= rt->active_rows_audit && bv != 0x80808080u) {
                rt->saw_bad_inactive_b = true;
                rt->bad_inactive_b_val = bv;
                rt->bad_inactive_b_row = b_row;
            }
        }
    }
    rt->barrier();
    const int m = lane >> 3;
    const int n = lane & 7;
    uint32_t sum = static_cast<uint32_t>(*acc_ptr);
    sum += dp4a_u8(rt->imma_a[slot][(m << 2) | 0], rt->imma_b[slot][(n << 2) | 0]);
    sum += dp4a_u8(rt->imma_a[slot][(m << 2) | 1], rt->imma_b[slot][(n << 2) | 1]);
    sum += dp4a_u8(rt->imma_a[slot][(m << 2) | 2], rt->imma_b[slot][(n << 2) | 2]);
    sum += dp4a_u8(rt->imma_a[slot][(m << 2) | 3], rt->imma_b[slot][(n << 2) | 3]);
    *acc_ptr = static_cast<int32_t>(sum);
}
"""


FIBER_ORACLE_MAIN = r"""
// Independent pure-math Contig64 U4 packer directly from imma_u4_experts.hpp spec.
static void pack_u4_contig64(const std::vector<uint8_t>& w_raw, int n_in, int n_pad,
                             uint4* dst_u4, uint32_t* wsums) {
    const int k128 = n_in / 128;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_u4);
    for (int r = 0; r < n_pad; ++r) {
        const uint8_t* qp = w_raw.data() + size_t(r) * size_t(n_in);
        uint32_t ws = 0;
        for (int c = 0; c < n_in; ++c) ws += uint32_t(qp[c] & 0xFu);
        wsums[r] = ws;
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = dst_u32 + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    const uint32_t b0 = (uint32_t(qp[off_e + 0]) & 0xFu) | ((uint32_t(qp[off_o + 0]) & 0xFu) << 4);
                    const uint32_t b1 = (uint32_t(qp[off_e + 1]) & 0xFu) | ((uint32_t(qp[off_o + 1]) & 0xFu) << 4);
                    const uint32_t b2 = (uint32_t(qp[off_e + 2]) & 0xFu) | ((uint32_t(qp[off_o + 2]) & 0xFu) << 4);
                    const uint32_t b3 = (uint32_t(qp[off_e + 3]) & 0xFu) | ((uint32_t(qp[off_o + 3]) & 0xFu) << 4);
                    out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

static void pack_x_linear(const std::vector<uint8_t>& x_raw, int rows, int n_in,
                          uint32_t* x_u32, uint32_t* x_sums) {
    const int k_u32 = n_in / 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* xr = x_raw.data() + size_t(r) * size_t(n_in);
        uint32_t xs = 0;
        for (int c = 0; c < n_in; ++c) xs += uint32_t(xr[c]);
        x_sums[r] = xs;
        for (int q = 0; q < k_u32; ++q) {
            x_u32[size_t(r) * size_t(k_u32) + size_t(q)] =
                uint32_t(xr[4 * q + 0]) | (uint32_t(xr[4 * q + 1]) << 8) |
                (uint32_t(xr[4 * q + 2]) << 16) | (uint32_t(xr[4 * q + 3]) << 24);
        }
    }
}

struct GuardedBuf {
    void* base = nullptr;
    size_t total_map = 0;
    void* ptr = nullptr;

    // Allocates [optional pre-guard page][payload aligned to tail][post-guard page].
    // If force_mod16_4 is true, forces (uintptr_t(ptr) & 15) == 4 while keeping payload near post-guard.
    void alloc(size_t bytes, bool pre_guard = false, size_t align = 16, bool force_mod16_4 = false) {
        const size_t ps = size_t(sysconf(_SC_PAGESIZE));
        const size_t need = bytes + (force_mod16_4 ? 16u : 0u);
        const size_t data_pages = (need + ps - 1) / ps;
        const size_t data_sz = std::max(ps, data_pages * ps);
        total_map = (pre_guard ? ps : 0u) + data_sz + ps;
        base = mmap(nullptr, total_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { std::perror("mmap guarded"); std::abort(); }
        char* p = static_cast<char*>(base);
        if (pre_guard) {
            if (mprotect(p, ps, PROT_NONE) != 0) { std::perror("mprotect pre"); std::abort(); }
            p += ps;
        }
        if (mprotect(p + data_sz, ps, PROT_NONE) != 0) { std::perror("mprotect post"); std::abort(); }
        const size_t padded = (bytes + align - 1) & ~(align - 1);
        char* cand = p + (data_sz - padded);
        if (force_mod16_4) {
            const uintptr_t rem = reinterpret_cast<uintptr_t>(cand) & 15u;
            const uintptr_t delta = (rem >= 4u) ? (rem - 4u) : (rem + 12u);
            cand -= delta;
            if ((reinterpret_cast<uintptr_t>(cand) & 15u) != 4u) {
                std::fprintf(stderr, "FATAL: failed to craft mod16==4 pointer\n");
                std::abort();
            }
        }
        ptr = cand;
    }

    void free_buf() {
        if (base && base != MAP_FAILED) munmap(base, total_map);
        base = nullptr;
        ptr = nullptr;
        total_map = 0;
    }
    ~GuardedBuf() { free_buf(); }
};

static uint32_t g_lcg = 0x2468ace1u;
static uint32_t rng_u32() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg;
}
static float rng_scale() {
    const uint32_t r = rng_u32();
    const float v = 0.05f + float(r & 0xFFFFu) * (1.0f / 65536.0f);
    return (r & 0x80000000u) ? -v : v;
}

static bool float_bit_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

enum Pattern {
    PAT_RANDOM = 0,
    PAT_ALL_ZERO = 1,    // w=0 (q=-8), x=0 (x=-128) -> max positive signed dot
    PAT_ALL_MAX = 2,     // w=15 (q=+7), x=255 (x=+127)
    PAT_NEG_EXTREME = 3, // w=0 (q=-8), x=255 (x=+127) -> max negative signed dot
    PAT_ZERO_POINT = 4,  // w=8 (q=0), x=128 (x=0) -> exact 0
    PAT_ALT_NIBBLE = 5,  // alternating 0/15 nibbles & 0x00/0xFF x -> catches even/odd step swap
};

static std::vector<int> select_ctas(int blocks, bool slice_only) {
    std::vector<int> ctas;
    if (!slice_only || blocks <= 12) {
        for (int b = 0; b < blocks; ++b) ctas.push_back(b);
        return ctas;
    }
    int cands[] = {0, 1, 2, 3, 4, blocks / 2 - 1, blocks / 2, blocks - 5, blocks - 4, blocks - 2, blocks - 1};
    for (int b : cands) {
        if (b >= 0 && b < blocks && std::find(ctas.begin(), ctas.end(), b) == ctas.end()) {
            ctas.push_back(b);
        }
    }
    return ctas;
}

static std::vector<float> run_oracle_case(int rows, int n_in, int n_pad, int logical_n_out,
                            float out_scale, Pattern pat, bool fixed_full,
                            int sched_mode, bool use_guards, bool slice_only, int seed,
                            bool x_mod16_4 = false) {
    g_lcg = 0x9e3779b9u ^ uint32_t(seed * 2654435761u);
    const int k128 = n_in / 128;
    const int blocks = n_pad / 16;
    const size_t w_u4_cnt = size_t(n_pad / 64) * size_t(k128) * 256u;
    const size_t x_u32_cnt = size_t(rows) * size_t(n_in / 4);
    const size_t y_cnt = size_t(rows) * size_t(logical_n_out);

    std::vector<uint8_t> w_raw(size_t(n_pad) * size_t(n_in));
    std::vector<uint8_t> x_raw(size_t(rows) * size_t(n_in));
    for (size_t i = 0; i < w_raw.size(); ++i) {
        switch (pat) {
            case PAT_RANDOM:      w_raw[i] = uint8_t(rng_u32() & 15u); break;
            case PAT_ALL_ZERO:    w_raw[i] = 0u; break;
            case PAT_ALL_MAX:     w_raw[i] = 15u; break;
            case PAT_NEG_EXTREME: w_raw[i] = 0u; break;
            case PAT_ZERO_POINT:  w_raw[i] = 8u; break;
            case PAT_ALT_NIBBLE:  w_raw[i] = ((i & 1u) ^ ((i >> 4) & 1u)) ? 15u : 0u; break;
        }
    }
    for (size_t i = 0; i < x_raw.size(); ++i) {
        switch (pat) {
            case PAT_RANDOM:      x_raw[i] = uint8_t(rng_u32() & 255u); break;
            case PAT_ALL_ZERO:    x_raw[i] = 0u; break;
            case PAT_ALL_MAX:     x_raw[i] = 255u; break;
            case PAT_NEG_EXTREME: x_raw[i] = 255u; break;
            case PAT_ZERO_POINT:  x_raw[i] = 128u; break;
            case PAT_ALT_NIBBLE:  x_raw[i] = ((i & 1u) ^ ((i >> 4) & 1u)) ? 255u : 0u; break;
        }
    }

    GuardedBuf gw, gws, gwsu, gx, gxs, gxsu, gy;
    std::vector<uint4> vw;
    std::vector<float> vws, vxs, vy;
    std::vector<uint32_t> vwsu, vx, vxsu;

    uint4* w_ptr = nullptr;
    float *ws_ptr = nullptr, *xs_ptr = nullptr, *y_ptr = nullptr;
    uint32_t *wsu_ptr = nullptr, *x_ptr = nullptr, *xsu_ptr = nullptr;

    if (use_guards) {
        gw.alloc(w_u4_cnt * sizeof(uint4), false, 16);
        gws.alloc(size_t(n_pad) * sizeof(float), false, 4);
        gwsu.alloc(size_t(n_pad) * sizeof(uint32_t), false, 4);
        gx.alloc(x_u32_cnt * sizeof(uint32_t), false, 4, x_mod16_4);
        gxs.alloc(size_t(rows) * sizeof(float), false, 4);
        gxsu.alloc(size_t(rows) * sizeof(uint32_t), false, 4);
        gy.alloc(y_cnt * sizeof(float), true, 4); // pre + post guard pages
        w_ptr = static_cast<uint4*>(gw.ptr);
        ws_ptr = static_cast<float*>(gws.ptr);
        wsu_ptr = static_cast<uint32_t*>(gwsu.ptr);
        x_ptr = static_cast<uint32_t*>(gx.ptr);
        xs_ptr = static_cast<float*>(gxs.ptr);
        xsu_ptr = static_cast<uint32_t*>(gxsu.ptr);
        y_ptr = static_cast<float*>(gy.ptr);
    } else {
        vw.resize(w_u4_cnt);
        vws.resize(size_t(n_pad));
        vwsu.resize(size_t(n_pad));
        vx.resize(x_u32_cnt);
        vxs.resize(size_t(rows));
        vxsu.resize(size_t(rows));
        vy.resize(y_cnt);
        w_ptr = vw.data();
        ws_ptr = vws.data();
        wsu_ptr = vwsu.data();
        x_ptr = vx.data();
        xs_ptr = vxs.data();
        xsu_ptr = vxsu.data();
        y_ptr = vy.data();
    }

    for (int r = 0; r < n_pad; ++r) ws_ptr[r] = rng_scale();
    for (int c = 0; c < rows; ++c) xs_ptr[c] = rng_scale();
    // Fill y with recognizable NaN-free canary so unexecuted/OOB writes stand out.
    const float kCanary = -777.25f;
    for (size_t i = 0; i < y_cnt; ++i) y_ptr[i] = kCanary;

    pack_u4_contig64(w_raw, n_in, n_pad, w_ptr, wsu_ptr);
    pack_x_linear(x_raw, rows, n_in, x_ptr, xsu_ptr);

    const std::vector<int> ctas = select_ctas(blocks, slice_only);
    CtaRuntime rt;
    rt.active_rows_audit = rows;
    rt.audit_inactive_b = !fixed_full;

    for (int bx : ctas) {
        rt.run(bx, sched_mode, [&]() {
            if (fixed_full) {
                imma_u4_c64_souter_decode_n8_kernel<1, true>(
                    w_ptr, ws_ptr, wsu_ptr, x_ptr, xs_ptr, xsu_ptr,
                    y_ptr, n_in, logical_n_out, rows, out_scale);
            } else {
                imma_u4_c64_souter_decode_n8_kernel<1, false>(
                    w_ptr, ws_ptr, wsu_ptr, x_ptr, xs_ptr, xsu_ptr,
                    y_ptr, n_in, logical_n_out, rows, out_scale);
            }
        });
    }

    if (rt.saw_bad_inactive_b) {
        std::fprintf(stderr, "FAIL: inactive B row %d leaked non-neutral value 0x%08x (rows=%d)\n",
                     rt.bad_inactive_b_row, rt.bad_inactive_b_val, rows);
        std::exit(2);
    }

    const uint64_t expected_imma = uint64_t(ctas.size()) * 128ull * 8ull * uint64_t(k128);
    if (rt.total_imma_issues != expected_imma) {
        std::fprintf(stderr, "FAIL: imma issue count mismatch got=%llu want=%llu\n",
                     (unsigned long long)rt.total_imma_issues, (unsigned long long)expected_imma);
        std::exit(3);
    }

    // Verify 0-ULP bit-exact match on every executed (col, row) and canary integrity on untouched rows.
    std::vector<uint8_t> executed(size_t(logical_n_out), 0);
    for (int bx : ctas) {
        for (int r16 = 0; r16 < 16; ++r16) {
            const int row = bx * 16 + r16;
            if (row >= logical_n_out) continue;
            executed[size_t(row)] = 1;
            const uint8_t* wr = w_raw.data() + size_t(row) * size_t(n_in);
            const float ws = ws_ptr[row] * out_scale;
            for (int col = 0; col < rows; ++col) {
                const uint8_t* xr = x_raw.data() + size_t(col) * size_t(n_in);
                int64_t sdot64 = 0;
                for (int k = 0; k < n_in; ++k) {
                    sdot64 += int64_t(int32_t(wr[k]) - 8) * int64_t(int32_t(xr[k]) - 128);
                }
                const float ref = float(int32_t(sdot64)) * (ws * xs_ptr[col]);
                const float got = y_ptr[size_t(col) * size_t(logical_n_out) + size_t(row)];
                if (!float_bit_eq(got, ref)) {
                    uint32_t ug = 0, ur = 0;
                    std::memcpy(&ug, &got, 4);
                    std::memcpy(&ur, &ref, 4);
                    std::fprintf(stderr,
                                 "FAIL 0-ULP: rows=%d n_in=%d n_pad=%d logical=%d pat=%d ff=%d sched=%d "
                                 "(col=%d, row=%d) got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                                 rows, n_in, n_pad, logical_n_out, int(pat), int(fixed_full), sched_mode,
                                 col, row, got, ug, ref, ur);
                    std::exit(4);
                }
            }
        }
    }
    if (slice_only) {
        for (int row = 0; row < logical_n_out; ++row) {
            if (executed[size_t(row)]) continue;
            for (int col = 0; col < rows; ++col) {
                const float got = y_ptr[size_t(col) * size_t(logical_n_out) + size_t(row)];
                if (!float_bit_eq(got, kCanary)) {
                    std::fprintf(stderr, "FAIL: untouched slice row=%d col=%d clobbered!\n", row, col);
                    std::exit(5);
                }
            }
        }
    }
    return std::vector<float>(y_ptr, y_ptr + y_cnt);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--oob-witness") == 0) {
        GuardedBuf gb;
        gb.alloc(16, false, 4);
        volatile const uint32_t* p = static_cast<const uint32_t*>(gb.ptr);
        const uint32_t sink = p[4]; // 1 word past end -> guaranteed SIGSEGV on PROT_NONE page
        std::printf("UNEXPECTED_NO_SIGSEGV=%u\n", sink);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--force-rows7-fixed-true") == 0) {
        // Adversarial dynamic mutant check: dispatching rows=7 to <1, true> MUST trap SIGSEGV on guard pages.
        run_oracle_case(7, 128, 64, 64, 1.0f, PAT_RANDOM, /*fixed_full=*/true, 0, /*use_guards=*/true, false, 99);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--guard-suite") == 0) {
        struct GCase { int rows, n_in, n_pad, logical; bool ff; bool x_mod16_4; };
        const GCase gcases[] = {
            {3, 128, 64, 50, false, false},
            {4, 128, 64, 50, false, true},   // 4B-aligned x_u32 (not 16B-aligned) proves no LDG.128 dependency
            {5, 256, 128, 100, false, false},
            {7, 256, 128, 100, false, false},
            {8, 128, 64, 64, true, false},
            {8, 128, 64, 64, true, true},    // 4B-aligned x_u32 on FIXED_FULL=true
            {8, 256, 128, 100, true, false},
            {8, 256, 128, 100, false, false},
        };
        int idx = 0;
        for (const auto& gc : gcases) {
            for (int sched = 0; sched < 3; ++sched) {
                run_oracle_case(gc.rows, gc.n_in, gc.n_pad, gc.logical, -1.5f, PAT_RANDOM,
                                gc.ff, sched, /*use_guards=*/true, false, 100 + idx * 7 + sched, gc.x_mod16_4);
            }
            ++idx;
        }
        std::printf("GUARD_SUITE_OK=%d\n", idx * 3);
        return 0;
    }

    // Main 0-ULP CCT matrix
    struct OCase {
        int rows, n_in, n_pad, logical;
        float out_scale;
        Pattern pat;
        bool ff;
        bool slice_only;
    };
    const OCase cases[] = {
        // Small & unaligned shapes across all rows 3..8
        {3, 128, 64, 64, 1.0f, PAT_RANDOM, false, false},
        {4, 256, 128, 100, -2.25f, PAT_RANDOM, false, false},
        {5, 256, 128, 100, 1e-3f, PAT_RANDOM, false, false},
        {6, 128, 64, 50, 0.0f, PAT_RANDOM, false, false},
        {7, 256, 128, 100, 3.5f, PAT_RANDOM, false, false},
        {8, 128, 64, 64, 1.0f, PAT_RANDOM, true, false},
        {8, 256, 128, 100, -2.25f, PAT_RANDOM, true, false},
        {8, 256, 128, 100, -2.25f, PAT_RANDOM, false, false}, // <1,true> vs <1,false> parity at rows=8
        // Extreme nibble/activation patterns + large K=2048/4096
        {3, 2048, 64, 64, 1.0f, PAT_ALL_ZERO, false, false},
        {8, 4096, 64, 64, 1.0f, PAT_ALL_ZERO, true, false},
        {5, 2048, 64, 64, -2.25f, PAT_ALL_MAX, false, false},
        {7, 4096, 64, 64, 1e-3f, PAT_NEG_EXTREME, false, false},
        {4, 2048, 64, 64, 1.0f, PAT_ZERO_POINT, false, false},
        {8, 2048, 64, 64, 0.75f, PAT_ALT_NIBBLE, true, false},
        {3, 2048, 64, 64, 0.75f, PAT_ALT_NIBBLE, false, false},
        // Realistic Qwen4 cliff dimensions: wq (8192) & wqkv_gate (12288) with sliced boundary CTAs
        {3, 2048, 8192, 8192, 1.0f, PAT_RANDOM, false, true},
        {7, 2048, 8192, 8180, -2.25f, PAT_RANDOM, false, true},
        {8, 2048, 8192, 8192, 1e-3f, PAT_RANDOM, true, true},
        {4, 2048, 12288, 12288, 1.0f, PAT_RANDOM, false, true},
        {6, 2048, 12288, 12270, 0.0f, PAT_RANDOM, false, true},
        {8, 2048, 12288, 12288, -2.25f, PAT_RANDOM, true, true},
        {5, 4096, 8192, 8192, 1.25f, PAT_ALT_NIBBLE, false, true},
        // Large-K (n_in=8192) extreme signed dot rounding & bias_k stress (|sdot| > 2^24)
        {3, 8192, 64, 64, 1.0f, PAT_ALL_ZERO, false, false},
        {8, 8192, 64, 64, -1.25f, PAT_NEG_EXTREME, true, false},
        {7, 8192, 64, 55, 0.5f, PAT_ALT_NIBBLE, false, false},
    };
    int executed_cases = 0;
    int idx = 0;
    for (const auto& c : cases) {
        const int n_sched = c.slice_only ? 2 : 3; // Forward + Reverse (+ Shuffle on full cases)
        std::vector<float> ref_y;
        for (int sched = 0; sched < n_sched; ++sched) {
            auto y_out = run_oracle_case(c.rows, c.n_in, c.n_pad, c.logical, c.out_scale, c.pat,
                                         c.ff, sched, /*use_guards=*/false, c.slice_only, 500 + idx * 13);
            if (sched == 0) {
                ref_y = std::move(y_out);
            } else if (ref_y.size() != y_out.size() ||
                       std::memcmp(ref_y.data(), y_out.data(), ref_y.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: schedule nondeterminism on case %d sched=%d\n", idx, sched);
                std::exit(6);
            }
            ++executed_cases;
        }
        ++idx;
    }
    // Direct bit-exact parity check: rows==8 <1, true> vs <1, false> on identical inputs
    {
        auto y_true = run_oracle_case(8, 256, 128, 100, -2.25f, PAT_RANDOM, true, 0, false, false, 7777);
        auto y_false = run_oracle_case(8, 256, 128, 100, -2.25f, PAT_RANDOM, false, 2, false, false, 7777);
        if (y_true.size() != y_false.size() ||
            std::memcmp(y_true.data(), y_false.data(), y_true.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: rows==8 <1,true> vs <1,false> parity mismatch\n");
            std::exit(7);
        }
        ++executed_cases;
    }
    std::printf("ORACLE_SUITE_OK=%d\n", executed_cases);
    return 0;
}
"""


HOST_DISPATCH_PRELUDE = r"""
// 被测 TU（imma_u4_experts.hip）在 MUSA 构建中定义 __MUSA_BUILD__=1；无此宏时
// host_fn 中的 `#else launch_u4_c64_fw_rocm(...)` ROCm 兜底分支被选中（该函数未
// 提取进 harness → undeclared）。harness 须与被测 TU 同口径定义本宏，r8/souter
// 活路径与全部动态变异体（DM1 等）所在分支保持不变。
#define __MUSA_BUILD__ 1
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;

static inline dim3 to_dim3(dim3 d) { return d; }
static inline dim3 to_dim3(int v) { return dim3(static_cast<unsigned>(v), 1u, 1u); }
static inline dim3 to_dim3(unsigned v) { return dim3(v, 1u, 1u); }

template <typename... Args>
static inline int stub_sink_args(Args&&...) { return 0; }

struct LaunchRec {
    std::string kernel;
    std::string tmpl;
    unsigned gx, gy, gz;
    unsigned bx, by, bz;
    size_t smem;
    const void* stream;
    bool has_souter_args;
    const void* w_u4;
    const void* w_scales;
    const void* w_sums;
    const void* x_u32;
    const void* x_scales;
    const void* x_sums;
    const void* y;
    int n_in;
    int logical_n_out;
    int rows;
    uint32_t out_scale_bits;
};
static std::vector<LaunchRec> g_launches;

static inline void stub_record_launch(const char* kernel, const char* tmpl,
                                      dim3 g, dim3 b, size_t smem, const void* st, int) {
    LaunchRec r{};
    r.kernel = kernel;
    r.tmpl = tmpl;
    r.gx = g.x; r.gy = g.y; r.gz = g.z;
    r.bx = b.x; r.by = b.y; r.bz = b.z;
    r.smem = smem;
    r.stream = st;
    r.has_souter_args = false;
    g_launches.push_back(r);
}

static inline void stub_record_souter_launch(const char* kernel, const char* tmpl,
                                             dim3 g, dim3 b, size_t smem, const void* st,
                                             const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
                                             const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                             float* y, int n_in, int logical_n_out, int rows, float out_scale) {
    LaunchRec r{};
    r.kernel = kernel;
    r.tmpl = tmpl;
    r.gx = g.x; r.gy = g.y; r.gz = g.z;
    r.bx = b.x; r.by = b.y; r.bz = b.z;
    r.smem = smem;
    r.stream = st;
    r.has_souter_args = true;
    r.w_u4 = w_u4;
    r.w_scales = w_scales;
    r.w_sums = w_sums;
    r.x_u32 = x_u32;
    r.x_scales = x_scales;
    r.x_sums = x_sums;
    r.y = y;
    r.n_in = n_in;
    r.logical_n_out = logical_n_out;
    r.rows = rows;
    std::memcpy(&r.out_scale_bits, &out_scale, 4);
    g_launches.push_back(r);
}

constexpr int kImmaU4GroupK = 256;
constexpr int kImmaU4MaxK = 32768;

inline bool imma_u4_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= kImmaU4GroupK && n_in <= kImmaU4MaxK && (n_in % kImmaU4GroupK) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}
inline bool imma_u3_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= kImmaU4MaxK && (n_in % 256) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
    bool is_u3 = false;
    size_t smooth_off = 0;
    int asym_group = 0;
    int u8_tail_rows = 0;
    size_t tail_off = 0;
    size_t tail_scales_off = 0;
};

// Stub non-tested sibling toggles; souter / souter_smemb / dense_256cta_r16 are live-extracted from source!
static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept { return false; }
static inline bool imma_musa_u3_lmhead_slc_swizzle_enabled() noexcept { return true; }
static inline bool imma_musa_u3_r4_2c_prequant_enabled() noexcept { return true; }
static inline bool imma_musa_u4_dense_r16_m1_enabled() noexcept { return true; }
static inline int imma_musa_u4_direct_m4_min() noexcept { return 4096; }
static inline int imma_musa_u4_direct_m2_min() noexcept { return 2048; }
"""


HOST_DISPATCH_MAIN = r"""
static constexpr float kTestOutScale = -2.375f; // IEEE-754 bits: 0xc0180000

static std::string format_launch(bool ok, const void* exp_st,
                                 const void* exp_wu4, const void* exp_wsc, const void* exp_wsu,
                                 const void* exp_xu32, const void* exp_xsc, const void* exp_xsu,
                                 const void* exp_y, int exp_nin, int exp_nout, int exp_rows) {
    char buf[384];
    if (!ok) {
        std::snprintf(buf, sizeof(buf), "RET=0 CNT=%zu", g_launches.size());
        return buf;
    }
    if (g_launches.size() != 1) {
        std::snprintf(buf, sizeof(buf), "RET=1 CNT=%zu", g_launches.size());
        return buf;
    }
    const auto& r = g_launches[0];
    const int st_ok = (r.stream == exp_st) ? 1 : 0;
    if (r.has_souter_args) {
        uint32_t exp_sc_bits = 0;
        const float sc = kTestOutScale;
        std::memcpy(&exp_sc_bits, &sc, 4);
        const int ptr_ok = (r.w_u4 == exp_wu4 && r.w_scales == exp_wsc && r.w_sums == exp_wsu &&
                            r.x_u32 == exp_xu32 && r.x_scales == exp_xsc && r.x_sums == exp_xsu &&
                            r.y == exp_y) ? 1 : 0;
        const int arg_ok = (ptr_ok && r.n_in == exp_nin && r.logical_n_out == exp_nout &&
                            r.rows == exp_rows && r.out_scale_bits == exp_sc_bits) ? 1 : 0;
        std::snprintf(buf, sizeof(buf),
                      "RET=1 CNT=1 K=%s%s G=%u B=%u SM=%zu ST=%d ARG=%d NOUT=%d",
                      r.kernel.c_str(), r.tmpl.c_str(), r.gx, r.bx, r.smem, st_ok, arg_ok, r.logical_n_out);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "RET=1 CNT=1 K=%s%s G=%u B=%u SM=%zu ST=%d",
                      r.kernel.c_str(), r.tmpl.c_str(), r.gx, r.bx, r.smem, st_ok);
    }
    return buf;
}

enum BadFlag {
    BAD_NONE = 0,
    BAD_NULL_BASE = 1,
    BAD_NULL_X = 2,
    BAD_NULL_Y = 3,
    BAD_NULL_STREAM = 4,
    BAD_NIN_MISMATCH = 5,
};

static std::string run_prequant(int rows, int n_in, int n_out, int n_pad,
                                bool is_u3 = false, int asym_group = 0,
                                bool unaligned_x4 = false, BadFlag bad = BAD_NONE) {
    alignas(16) static uint8_t dummy_w[256] = {};
    alignas(16) static uint32_t dummy_x[64] = {};
    static float dummy_f[64] = {};
    static uint32_t dummy_u[64] = {};
    static float dummy_y[64] = {};
    int dummy_stream = 1;

    const uint32_t* x_ptr = unaligned_x4 ? (dummy_x + 1) : dummy_x;
    ImmaU4DenseMeta w{};
    w.base = (bad == BAD_NULL_BASE) ? nullptr : dummy_w;
    w.n_in = n_in;
    w.n_out = n_out;
    w.n_out_padded = n_pad;
    w.scales_off = 64;
    w.wsums_off = 128;
    w.is_u3 = is_u3;
    w.asym_group = asym_group;

    ImmaCompactX cx{};
    cx.x_u32 = (bad == BAD_NULL_X) ? nullptr : x_ptr;
    cx.x_scales = dummy_f;
    cx.x_sums = dummy_u;
    cx.n_in = (bad == BAD_NIN_MISMATCH) ? (n_in + 128) : n_in;
    cx.rows = rows;

    float* y_ptr = (bad == BAD_NULL_Y) ? nullptr : dummy_y;
    void* st_ptr = (bad == BAD_NULL_STREAM) ? nullptr : static_cast<void*>(&dummy_stream);

    g_launches.clear();
    const bool ok = imma_u4_dense_decode_prequant(w, cx, y_ptr, st_ptr, kTestOutScale);
    return format_launch(ok, st_ptr,
                         dummy_w, dummy_w + w.scales_off, dummy_w + w.wsums_off,
                         x_ptr, dummy_f, dummy_u, y_ptr, n_in, n_out, rows);
}

static std::string run_try_helper(int rows, int n_in, int n_out, int n_pad) {
    alignas(16) static uint4 dummy_w[4] = {};
    static float dummy_f[4] = {};
    static uint32_t dummy_u[4] = {};
    static float dummy_y[4] = {};
    int dummy_stream = 1;

    ImmaCompactX cx{};
    cx.x_u32 = dummy_u;
    cx.x_scales = dummy_f;
    cx.x_sums = dummy_u;
    cx.n_in = n_in;
    cx.rows = rows;

    g_launches.clear();
    const bool ok = imma_u4_try_r8_souter_dispatch(
        dummy_w, dummy_f, dummy_u, cx, dummy_y, n_in, n_out, n_pad, kTestOutScale, &dummy_stream);
    return format_launch(ok, &dummy_stream,
                         dummy_w, dummy_f, dummy_u,
                         dummy_u, dummy_f, dummy_u, dummy_y, n_in, n_out, rows);
}

int main() {
    struct PreCase {
        const char* tag;
        int rows, n_in, n_out, n_pad;
        bool is_u3;
        int asym;
        bool unaligned_x4;
        BadFlag bad;
    };
    const PreCase pre_cases[] = {
        // Core row x n_pad sweep (rows 1..9, 16 including rows=6)
        {"r1_n2048",     1, 2048,   2048,   2048, false, 0, false, BAD_NONE},
        {"r1_n8192",     1, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r2_n4096",     2, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r2_n8192",     2, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r2_n12288",    2, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r3_n64",       3, 2048,     64,     64, false, 0, false, BAD_NONE},
        {"r3_n2048",     3, 2048,   2048,   2048, false, 0, false, BAD_NONE},
        {"r3_n4096",     3, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r3_n8192",     3, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r3_n12288",    3, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r4_n4096",     4, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r4_n8192",     4, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r4_n12288",    4, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r5_n2048",     5, 2048,   2048,   2048, false, 0, false, BAD_NONE},
        {"r5_n4096",     5, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r5_n8192",     5, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r5_n12288",    5, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r5_n16384",    5, 2048,  16384,  16384, false, 0, false, BAD_NONE},
        {"r5_n248320",   5, 2048, 248320, 248320, false, 0, false, BAD_NONE},
        {"r6_n4096",     6, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r6_n8192",     6, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r7_n8192",     7, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r7_n12288",    7, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r8_n64",       8, 2048,     64,     64, false, 0, false, BAD_NONE},
        {"r8_n2048",     8, 2048,   2048,   2048, false, 0, false, BAD_NONE},
        {"r8_n4096",     8, 2048,   4096,   4096, false, 0, false, BAD_NONE},
        {"r8_n8192",     8, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r8_n12288",    8, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r8_n248320",   8, 2048, 248320, 248320, false, 0, false, BAD_NONE},
        {"r9_n8192",     9, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        {"r16_n12288",  16, 2048,  12288,  12288, false, 0, false, BAD_NONE},
        {"r17_n8192",   17, 2048,   8192,   8192, false, 0, false, BAD_NONE},
        // Algorithm G split axis: logical n_out vs n_out_padded (implicit 0, cross-4096, cross-64, invalid)
        {"pad_cross4096", 4, 2048,  4096,   4160, false, 0, false, BAD_NONE}, // n_out<=4096 but n_pad>4096!
        {"pad_at4096",    4, 2048,  4090,   4096, false, 0, false, BAD_NONE}, // n_out<4096 & n_pad==4096
        {"pad_implicit",  8, 2048,  8192,      0, false, 0, false, BAD_NONE}, // n_out_padded==0 -> n_pad=8192
        {"pad_cross64",   3, 2048,    48,     64, false, 0, false, BAD_NONE}, // n_out<64 but n_pad==64
        {"pad_lt_nout",   4, 2048,  8192,   4096, false, 0, false, BAD_NONE}, // invalid n_pad < n_out -> RET=0
        // Non-1024-multiple n_in (eligible for U4 & souter, ineligible for 256CTA/128CTA)
        {"nin512_r4_4k",  4,  512,  4096,   4096, false, 0, false, BAD_NONE},
        {"nin512_r4_8k",  4,  512,  8192,   8192, false, 0, false, BAD_NONE},
        {"nin768_r6_2k",  6,  768,  2048,   2048, false, 0, false, BAD_NONE},
        // 4-byte-aligned x_u32 (not 16-byte-aligned): souter<1> accepts, smemb<2> rejects!
        {"x4b_r5_n8192",  5, 2048,  8192,   8192, false, 0, true,  BAD_NONE},
        {"x4b_r9_n8192",  9, 2048,  8192,   8192, false, 0, true,  BAD_NONE},
        // U3 / asym / invalid entry guards (must never be bypassed by r8 helper)
        {"u3_r3_n8192",   3, 2048,  8192,   8192, true,  0, false, BAD_NONE},
        {"u3_r8_n8192",   8, 2048,  8192,   8192, true,  0, false, BAD_NONE},
        {"asym64_r4",     4, 2048,  8192,   8192, false, 64, false, BAD_NONE},
        {"asym128_r8",    8, 2048,  8192,   8192, false, 128, false, BAD_NONE},
        {"nin192_r4",     4,  192,  8192,   8192, false, 0, false, BAD_NONE},
        {"bad_null_base", 4, 2048,  8192,   8192, false, 0, false, BAD_NULL_BASE},
        {"bad_null_x",    4, 2048,  8192,   8192, false, 0, false, BAD_NULL_X},
        {"bad_null_y",    4, 2048,  8192,   8192, false, 0, false, BAD_NULL_Y},
        {"bad_null_st",   4, 2048,  8192,   8192, false, 0, false, BAD_NULL_STREAM},
        {"bad_nin_mis",   4, 2048,  8192,   8192, false, 0, false, BAD_NIN_MISMATCH},
        {"bad_rows0",     0, 2048,  8192,   8192, false, 0, false, BAD_NONE},
        {"bad_rows33",   33, 2048,  8192,   8192, false, 0, false, BAD_NONE},
    };
    for (const auto& c : pre_cases) {
        const std::string res = run_prequant(
            c.rows, c.n_in, c.n_out, c.n_pad, c.is_u3, c.asym, c.unaligned_x4, c.bad);
        std::printf("PRE %s => %s\n", c.tag, res.c_str());
    }

    // Direct micro-boundary checks on imma_u4_try_r8_souter_dispatch (not masked by imma_u4_eligible_shape)
    struct HelperCase { const char* tag; int rows, n_in, n_out, n_pad; };
    const HelperCase hcases[] = {
        {"h_nin192",    4,  192, 8192, 8192},
        {"h_npad4104",  4, 2048, 4100, 4104},
        {"h_npad4096",  4, 2048, 4096, 4096},
        {"h_npad4112",  4, 2048, 4100, 4112},
        {"h_npad48",    4, 2048,   48,   48},
        {"h_npad0",     4, 2048,    0,    0},
        {"h_npad_neg",  4, 2048,   64,  -64},
        {"h_npad64_r8", 8, 2048,   64,   64},
        {"h_r2",        2, 2048, 8192, 8192},
        {"h_r9",        9, 2048, 8192, 8192},
    };
    for (const auto& c : hcases) {
        const std::string res = run_try_helper(c.rows, c.n_in, c.n_out, c.n_pad);
        std::printf("HLP %s => %s\n", c.tag, res.c_str());
    }
    return 0;
}
"""


# ============================================================================
# Test Suite
# ============================================================================
class MusaWaveX40U4R8SouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC.read_text(encoding="utf-8")
        cls.clean_src = strip_comments(cls.raw_src)
        cls.tmp = tempfile.TemporaryDirectory(prefix="wave_x40_u4_r8_souter_")
        cls.tmpdir = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _build_env_probe(self, clean_src: str, name: str) -> pathlib.Path:
        _, mode_full, _ = slice_fn(clean_src, "imma_musa_u4_dense_r8_souter_mode")
        self.assertIsNotNone(mode_full, "imma_musa_u4_dense_r8_souter_mode missing")
        bin_path = self.tmpdir / name
        compile_cpp(ENV_PROBE_TEMPLATE.format(mode_fn=mode_full), bin_path)
        return bin_path

    def _build_kernel_oracle(self, clean_src: str, name: str) -> pathlib.Path:
        _, mma_fn, _ = slice_fn(clean_src, "imma_u8_m16n8k16")
        _, kern_fn, _ = slice_fn(clean_src, "imma_u4_c64_souter_decode_n8_kernel")
        self.assertIsNotNone(mma_fn, "imma_u8_m16n8k16 missing")
        self.assertIsNotNone(kern_fn, "imma_u4_c64_souter_decode_n8_kernel missing")
        code = "\n".join([FIBER_ORACLE_PRELUDE, mma_fn, kern_fn, FIBER_ORACLE_MAIN])
        bin_path = self.tmpdir / name
        compile_cpp(code, bin_path)
        return bin_path

    def _build_host_dispatch(self, clean_src: str, name: str) -> pathlib.Path:
        _, r16_256_fn, _ = slice_fn(clean_src, "imma_musa_dense_256cta_r16_enabled")
        _, souter_fn, _ = slice_fn(clean_src, "imma_musa_u4_dense_souter_enabled")
        _, smemb_fn, _ = slice_fn(clean_src, "imma_musa_u4_dense_souter_smemb_enabled")
        _, mode_fn, _ = slice_fn(clean_src, "imma_musa_u4_dense_r8_souter_mode")
        _, helper_fn, _ = slice_fn(clean_src, "imma_u4_try_r8_souter_dispatch")
        _, host_fn, _ = slice_fn(clean_src, "imma_u4_dense_decode_prequant")
        self.assertIsNotNone(r16_256_fn, "imma_musa_dense_256cta_r16_enabled missing")
        self.assertIsNotNone(souter_fn, "imma_musa_u4_dense_souter_enabled missing")
        self.assertIsNotNone(smemb_fn, "imma_musa_u4_dense_souter_smemb_enabled missing")
        self.assertIsNotNone(mode_fn, "imma_musa_u4_dense_r8_souter_mode missing")
        self.assertIsNotNone(helper_fn, "imma_u4_try_r8_souter_dispatch missing")
        self.assertIsNotNone(host_fn, "imma_u4_dense_decode_prequant missing")
        helper_stub = rewrite_launches_to_stubs(helper_fn)
        host_stub = rewrite_launches_to_stubs(host_fn)
        code = "\n".join(
            [
                HOST_DISPATCH_PRELUDE,
                r16_256_fn,
                souter_fn,
                smemb_fn,
                mode_fn,
                helper_stub,
                host_stub,
                HOST_DISPATCH_MAIN,
            ]
        )
        bin_path = self.tmpdir / name
        compile_cpp(code, bin_path)
        return bin_path

    def _run_dispatch_map(self, bin_path: pathlib.Path, env_overrides: Dict[str, Optional[str]]) -> Dict[str, str]:
        env = os.environ.copy()
        for k in (ENV_R8, ENV_SOUTER, ENV_SMEMB, ENV_256CTA, ENV_256CTA_R16, ENV_128CTA):
            env.pop(k, None)
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 0, f"dispatch harness failed: {res.stderr}")
        out: Dict[str, str] = {}
        for line in res.stdout.splitlines():
            m = re.match(r"^(?:PRE|HLP)\s+(\S+)\s+=>\s+(.+)$", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
        return out

    # ------------------------------------------------------------------------
    # R1: Static Contract & Existing X38/X34A Lock Audit
    # ------------------------------------------------------------------------
    def test_r1_static_contract_and_lock_preservation(self) -> None:
        errs = audit_static(self.clean_src)
        self.assertEqual(errs, [], f"Static audit failed: {errs}")

    # ------------------------------------------------------------------------
    # R2: Fail-Closed Env Mode CCT (live-extracted C++20 subprocess)
    # ------------------------------------------------------------------------
    def test_r2_fail_closed_env_mode_cct(self) -> None:
        probe = self._build_env_probe(self.clean_src, "env_probe")

        # Valid value x sibling-env isolation table
        valid_table = [
            (None, {"HERD_MUSA_U4_DENSE_SOUTER": "0", "HERD_MUSA_DENSE_256CTA": "0"}, 1),
            ("", {"HERD_MUSA_U4_DENSE_SOUTER": "1", "HERD_MUSA_U4_DENSE_SOUTER_SMEMB": "1"}, 1),
            ("1", {"HERD_MUSA_DENSE_256CTA": "1"}, 1),
            ("0", {"HERD_MUSA_U4_DENSE_SOUTER": "1", "HERD_MUSA_DENSE_256CTA": "0"}, 0),
            ("2", {"HERD_MUSA_U4_DENSE_SOUTER": "0", "HERD_MUSA_DENSE_256CTA": "1"}, 2),
        ]
        for val, siblings, expected in valid_table:
            with self.subTest(env_val=val, siblings=siblings):
                env = os.environ.copy()
                env.pop(ENV_R8, None)
                if val is not None:
                    env[ENV_R8] = val
                env.update(siblings)
                res = subprocess.run([str(probe)], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(res.returncode, 0, f"unexpected rc={res.returncode} stderr={res.stderr}")
                self.assertEqual(res.stdout.strip(), f"MODE={expected} CACHED={expected}")

        # 20 adversarial malformed inputs must abort fail-closed and name ENV_R8 in stderr
        invalid_vals = [
            "3", "-1", "true", "false", "01", "10", "02", "20",
            "1 ", " 1", "2 ", "0 ", "yes", "abc",
            "\t1", "1\n", "+1", "0x1", "256", " ",
        ]
        for bad in invalid_vals:
            with self.subTest(bad_env=bad):
                env = os.environ.copy()
                env[ENV_R8] = bad
                res = subprocess.run([str(probe)], env=env, capture_output=True, text=True, timeout=10)
                self.assertTrue(
                    is_sigabrt(res.returncode),
                    f"bad={bad!r} expected SIGABRT, got rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}",
                )
                self.assertIn(ENV_R8, res.stderr)
                self.assertIn(bad, res.stderr)

    # ------------------------------------------------------------------------
    # R3: 128-Fiber ucontext 0-ULP Oracle + mprotect(PROT_NONE) Guard Pages
    # ------------------------------------------------------------------------
    def test_r3_fiber_0ulp_oracle_and_guard_pages(self) -> None:
        oracle = self._build_kernel_oracle(self.clean_src, "fiber_oracle")

        # Positive witness: verify PROT_NONE guard page traps 1-word OOB with SIGSEGV
        wit = subprocess.run([str(oracle), "--oob-witness"], capture_output=True, text=True, timeout=10)
        self.assertTrue(
            is_sigsegv(wit.returncode),
            f"OOB positive witness did not SIGSEGV: rc={wit.returncode} out={wit.stdout} err={wit.stderr}",
        )

        # Full 0-ULP CCT matrix (rows 3..8, n_in 128..4096, logical 50..12288, extreme patterns)
        res = subprocess.run([str(oracle)], capture_output=True, text=True, timeout=60)
        self.assertEqual(
            res.returncode,
            0,
            f"0-ULP oracle failed rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("ORACLE_SUITE_OK=", res.stdout)

        # Guard-page OOB suite across all 7 buffers on unaligned logical_n_out & rows < 8
        gres = subprocess.run([str(oracle), "--guard-suite"], capture_output=True, text=True, timeout=60)
        self.assertEqual(
            gres.returncode,
            0,
            f"Guard-page suite failed rc={gres.returncode}\nSTDOUT:\n{gres.stdout}\nSTDERR:\n{gres.stderr}",
        )
        self.assertIn("GUARD_SUITE_OK=24", gres.stdout)

    # ------------------------------------------------------------------------
    # R4: Live-Extracted Host Dispatch CCT (with full 11-arg, smem, stream & sibling env audit)
    # ------------------------------------------------------------------------
    def test_r4_host_dispatch_cct(self) -> None:
        disp = self._build_host_dispatch(self.clean_src, "host_dispatch")

        def exp_souter(n8: int, ff: bool, n_pad: int, logical_n_out: Optional[int] = None) -> str:
            nout = n_pad if logical_n_out is None else logical_n_out
            return (
                f"RET=1 CNT=1 K=imma_u4_c64_souter_decode_n8_kernel<{n8},{'true' if ff else 'false'}> "
                f"G={n_pad >> 4} B=128 SM=0 ST=1 ARG=1 NOUT={nout}"
            )

        def exp_souter1(ff: bool, n_pad: int, logical_n_out: Optional[int] = None) -> str:
            return exp_souter(1, ff, n_pad, logical_n_out)

        def exp_souter2(ff: bool, n_pad: int, logical_n_out: Optional[int] = None) -> str:
            return exp_souter(2, ff, n_pad, logical_n_out)

        def exp_smemb2(ff: bool, n_pad: int) -> str:
            return (
                f"RET=1 CNT=1 K=imma_u4_c64_souter_smemb_decode_n8_kernel<2,{'true' if ff else 'false'}> "
                f"G={n_pad >> 4} B=128 SM=0 ST=1"
            )

        def exp_256cta(r_t: int, n_pad: int) -> str:
            return f"RET=1 CNT=1 K=imma_u4_c64_prequant_256cta_rN_kernel<{r_t}> G={n_pad >> 3} B=256 SM=0 ST=1"

        def exp_128cta(r_t: int, n_pad: int) -> str:
            return f"RET=1 CNT=1 K=imma_u4_c64_prequant_128cta_rN_kernel<{r_t}> G={n_pad >> 4} B=256 SM=0 ST=1"

        def exp_direct4(n_pad: int, n8: int = 1) -> str:
            return f"RET=1 CNT=1 K=imma_u4_c64_direct_decode_kernel<4,false,{n8}> G={n_pad >> 6} B=128 SM=0 ST=1"

        def exp_direct1(n_pad: int, n8: int = 1) -> str:
            return f"RET=1 CNT=1 K=imma_u4_c64_direct_decode_kernel<1,false,{n8}> G={n_pad >> 4} B=128 SM=0 ST=1"

        # Table of (config_name, env_overrides, expected_outcomes_map)
        configs: List[Tuple[str, Dict[str, Optional[str]], Dict[str, str]]] = [
            (
                "mode_default_256on",
                {ENV_R8: None, ENV_256CTA: "1", ENV_128CTA: "1"},
                {
                    # rows 3..8 (all 6 values including 6) & n_pad > 4096 (incl. 16384 & 248320) -> souter<1>
                    "r3_n8192": exp_souter1(False, 8192),
                    "r3_n12288": exp_souter1(False, 12288),
                    "r4_n8192": exp_souter1(False, 8192),
                    "r4_n12288": exp_souter1(False, 12288),
                    "r5_n8192": exp_souter1(False, 8192),
                    "r5_n12288": exp_souter1(False, 12288),
                    "r5_n16384": exp_souter1(False, 16384),
                    "r5_n248320": exp_souter1(False, 248320),
                    "r6_n8192": exp_souter1(False, 8192),
                    "r7_n8192": exp_souter1(False, 8192),
                    "r7_n12288": exp_souter1(False, 12288),
                    "r8_n8192": exp_souter1(True, 8192),
                    "r8_n12288": exp_souter1(True, 12288),
                    "r8_n248320": exp_souter1(True, 248320),
                    # mode=1 MUST NOT touch n_pad <= 4096
                    "r3_n2048": exp_256cta(4, 2048),
                    "r3_n4096": exp_256cta(4, 4096),
                    "r4_n4096": exp_256cta(4, 4096),
                    "r5_n2048": exp_256cta(8, 2048),
                    "r5_n4096": exp_256cta(8, 4096),
                    "r6_n4096": exp_256cta(8, 4096),
                    "r8_n2048": exp_256cta(8, 2048),
                    "r8_n4096": exp_256cta(8, 4096),
                    "r3_n64": exp_direct1(64, 1),
                    # Algorithm G split-axis witnesses: logical n_out vs n_pad
                    "pad_cross4096": exp_souter1(False, 4160, logical_n_out=4096),
                    "pad_at4096": exp_256cta(4, 4096),
                    "pad_implicit": exp_souter1(True, 8192, logical_n_out=8192),
                    "pad_cross64": exp_direct1(64, 1),
                    "pad_lt_nout": "RET=0 CNT=0",
                    # Non-1024-multiple n_in (512, 768)
                    "nin512_r4_4k": exp_direct4(4096, 1),
                    "nin512_r4_8k": exp_souter1(False, 8192),
                    "nin768_r6_2k": "RET=1 CNT=1 K=imma_u4_c64_direct_decode_kernel<2,false,1> G=64 B=128 SM=0 ST=1",
                    # 4B-aligned x_u32 still accepted by souter<1> & souter<2>
                    "x4b_r5_n8192": exp_souter1(False, 8192),
                    "x4b_r9_n8192": exp_souter2(False, 8192),
                    # rows 1, 2, 9, 16, 17 untouched
                    "r1_n2048": exp_256cta(2, 2048),
                    "r1_n8192": "RET=1 CNT=1 K=imma_u4_c64_fw_r1_kernel<256,true> G=128 B=256 SM=0 ST=1",
                    "r2_n4096": exp_256cta(2, 4096),
                    "r2_n8192": "RET=1 CNT=1 K=imma_u4_c64_fw_rN_kernel<256,true,2> G=128 B=256 SM=0 ST=1",
                    "r2_n12288": "RET=1 CNT=1 K=imma_u4_c64_fw_rN_kernel<256,true,2> G=192 B=256 SM=0 ST=1",
                    "r9_n8192": exp_souter2(False, 8192),
                    "r16_n12288": exp_souter2(True, 12288),
                    "r17_n8192": exp_direct4(8192, 3),
                    # U3 / asym_group / entry guards never bypassed
                    "u3_r3_n8192": "RET=1 CNT=1 K=imma_u3_g256_dense_r4_2c_prequant_kernel<false> G=128 B=256 SM=0 ST=1",
                    "u3_r8_n8192": "RET=1 CNT=1 K=imma_u3_g256_dense_r4_2c_prequant_kernel<true> G=2 B=256 SM=0 ST=1",
                    "asym64_r4": "RET=0 CNT=0",
                    "asym128_r8": "RET=0 CNT=0",
                    "nin192_r4": "RET=0 CNT=0",
                    "bad_null_base": "RET=0 CNT=0",
                    "bad_null_x": "RET=0 CNT=0",
                    "bad_null_y": "RET=0 CNT=0",
                    "bad_null_st": "RET=0 CNT=0",
                    "bad_nin_mis": "RET=0 CNT=0",
                    "bad_rows0": "RET=0 CNT=0",
                    "bad_rows33": "RET=0 CNT=0",
                    # Direct helper micro-boundaries
                    "h_nin192": "RET=0 CNT=0",
                    "h_npad4104": "RET=0 CNT=0",
                    "h_npad4096": "RET=0 CNT=0",
                    "h_npad4112": exp_souter1(False, 4112, logical_n_out=4100),
                    "h_npad48": "RET=0 CNT=0",
                    "h_npad0": "RET=0 CNT=0",
                    "h_npad_neg": "RET=0 CNT=0",
                    "h_npad64_r8": "RET=0 CNT=0",
                    "h_r2": "RET=0 CNT=0",
                    "h_r9": "RET=0 CNT=0",
                },
            ),
            (
                "mode_1_256off_128on",
                {ENV_R8: "1", ENV_256CTA: "0", ENV_128CTA: "1"},
                {
                    "r3_n8192": exp_souter1(False, 8192),
                    "r8_n12288": exp_souter1(True, 12288),
                    "r3_n4096": exp_128cta(4, 4096),
                    "r5_n4096": exp_128cta(8, 4096),
                    "r8_n2048": exp_128cta(8, 2048),
                    "r2_n8192": "RET=1 CNT=1 K=imma_u4_c64_fw_rN_kernel<256,true,2> G=128 B=256 SM=0 ST=1",
                },
            ),
            (
                "mode_1_256off_128off_souter9_off",
                {ENV_R8: "1", ENV_256CTA: "0", ENV_128CTA: "0", ENV_SOUTER: "0"},
                {
                    # Closing sibling ENV_SOUTER=0 must NOT disable rows 3..8 souter<1>!
                    "r3_n8192": exp_souter1(False, 8192),
                    "r8_n12288": exp_souter1(True, 12288),
                    "r3_n4096": exp_direct4(4096, 1),
                    # rows 9..16 cleanly fall back to B1 direct<1,false,2>
                    "r9_n8192": exp_direct1(8192, 2),
                    "r16_n12288": exp_direct1(12288, 2),
                },
            ),
            (
                "mode_2_all_npad_ge64",
                {ENV_R8: "2", ENV_256CTA: "1", ENV_128CTA: "1"},
                {
                    "r3_n64": exp_souter1(False, 64),
                    "r3_n2048": exp_souter1(False, 2048),
                    "r3_n4096": exp_souter1(False, 4096),
                    "r3_n8192": exp_souter1(False, 8192),
                    "r5_n2048": exp_souter1(False, 2048),
                    "r5_n4096": exp_souter1(False, 4096),
                    "r6_n4096": exp_souter1(False, 4096),
                    "r7_n12288": exp_souter1(False, 12288),
                    "r8_n64": exp_souter1(True, 64),
                    "r8_n2048": exp_souter1(True, 2048),
                    "r8_n4096": exp_souter1(True, 4096),
                    "r8_n8192": exp_souter1(True, 8192),
                    "r8_n12288": exp_souter1(True, 12288),
                    "pad_at4096": exp_souter1(False, 4096, logical_n_out=4090),
                    "pad_cross64": exp_souter1(False, 64, logical_n_out=48),
                    "nin512_r4_4k": exp_souter1(False, 4096),
                    "nin768_r6_2k": exp_souter1(False, 2048),
                    # Non-target rows / U3 / asym / n_pad<64 still guarded
                    "r1_n2048": exp_256cta(2, 2048),
                    "r2_n4096": exp_256cta(2, 4096),
                    "r2_n8192": "RET=1 CNT=1 K=imma_u4_c64_fw_rN_kernel<256,true,2> G=128 B=256 SM=0 ST=1",
                    "r9_n8192": exp_souter2(False, 8192),
                    "r16_n12288": exp_souter2(True, 12288),
                    "u3_r8_n8192": "RET=1 CNT=1 K=imma_u3_g256_dense_r4_2c_prequant_kernel<true> G=2 B=256 SM=0 ST=1",
                    "h_npad48": "RET=0 CNT=0",
                    "h_npad0": "RET=0 CNT=0",
                    "h_npad_neg": "RET=0 CNT=0",
                    "h_npad64_r8": exp_souter1(True, 64),
                    "h_nin192": "RET=0 CNT=0",
                    "h_npad4104": "RET=0 CNT=0",
                },
            ),
            (
                "mode_2_with_smemb_on",
                {ENV_R8: "2", ENV_SMEMB: "1", ENV_256CTA: "0", ENV_128CTA: "0"},
                {
                    # rows 3..8 always hit souter<1> regardless of x_u32 16B alignment or ENV_SMEMB=1
                    "r3_n4096": exp_souter1(False, 4096),
                    "x4b_r5_n8192": exp_souter1(False, 8192),
                    "r8_n8192": exp_souter1(True, 8192),
                    # rows 9..16 hit smemb<2> when 16B aligned, fall back to souter<2> when 4B aligned
                    "r9_n8192": exp_smemb2(False, 8192),
                    "r16_n12288": exp_smemb2(True, 12288),
                    "x4b_r9_n8192": exp_souter2(False, 8192),
                },
            ),
            (
                "mode_0_256on",
                {ENV_R8: "0", ENV_256CTA: "1", ENV_128CTA: "1"},
                {
                    # Legacy cliff restored when HERD_MUSA_U4_DENSE_R8_SOUTER=0
                    "r3_n8192": exp_direct4(8192),
                    "r4_n12288": exp_direct4(12288),
                    "r5_n8192": exp_256cta(8, 8192),
                    "r5_n16384": exp_256cta(8, 16384),
                    "r5_n248320": exp_direct4(248320, 1),
                    "r7_n12288": exp_256cta(8, 12288),
                    "r8_n8192": exp_256cta(8, 8192),
                    "r8_n12288": exp_256cta(8, 12288),
                    "r3_n4096": exp_256cta(4, 4096),
                    # Closing ENV_R8=0 must NOT disable rows 9..16 souter<2>!
                    "r9_n8192": exp_souter2(False, 8192),
                    "r16_n12288": exp_souter2(True, 12288),
                    "h_npad4112": "RET=0 CNT=0",
                },
            ),
            (
                "mode_0_256off",
                {ENV_R8: "0", ENV_256CTA: "0", ENV_128CTA: "1"},
                {
                    "r3_n8192": exp_direct4(8192),
                    "r5_n8192": exp_direct4(8192),
                    "r8_n12288": exp_direct4(12288),
                    "r8_n4096": exp_128cta(8, 4096),
                },
            ),
        ]

        for cname, env_ov, expected in configs:
            with self.subTest(config=cname):
                got = self._run_dispatch_map(disp, env_ov)
                for tag, want in expected.items():
                    self.assertIn(tag, got, f"missing tag {tag} in dispatch output")
                    self.assertEqual(got[tag], want, f"[{cname}] tag={tag}: got={got[tag]} want={want}")

    # ------------------------------------------------------------------------
    # R5: Static (14) + Live-Compiled Dynamic (6) Single-Fault Mutant Kills
    # ------------------------------------------------------------------------
    def test_r5_static_and_dynamic_single_fault_mutants(self) -> None:
        # ---- Part A: 14 single-fault static mutants killed by exact rule ID ----
        base = self.clean_src
        static_mutants: List[Tuple[str, str, str]] = [
            (
                "SM01_drop_env_fn",
                "R1_ENV_MISSING",
                base.replace("imma_musa_u4_dense_r8_souter_mode(", "imma_musa_u4_dense_r8_souter_mode_REMOVED(", 1),
            ),
            (
                "SM02_default_off",
                "R1_ENV_DEFAULT",
                base.replace(
                    "if (!v || v[0] == '\\0') return 1;",
                    "if (!v || v[0] == '\\0') return 0;",
                    1,
                ),
            ),
            (
                "SM03_drop_mode2",
                "R1_ENV_TWO",
                self._mutate_fn(base, "imma_musa_u4_dense_r8_souter_mode", "if (v[0] == '2' && v[1] == '\\0') return 2;", ""),
            ),
            (
                "SM04_drop_abort",
                "R1_ENV_ABORT",
                self._mutate_fn(base, "imma_musa_u4_dense_r8_souter_mode", "std::abort();", "return 0;"),
            ),
            (
                "SM05_drop_helper_call",
                "R1_HOST_NO_CALL",
                self._mutate_fn(
                    base,
                    "imma_u4_dense_decode_prequant",
                    "if (imma_u4_try_r8_souter_dispatch(w_u4, w_scales, w_sums, cx, y, w.n_in, w.n_out, n_pad, out_scale, st)) {",
                    "if (false) {",
                ),
            ),
            (
                "SM06_call_after_256cta",
                "R1_HOST_BEFORE_256CTA",
                self._move_r8_call_after_256cta(base),
            ),
            (
                "SM07_inline_breaks_x38_lock",
                "R1_X38_ORDER_LOCK",
                self._mutate_fn(
                    base,
                    "imma_u4_dense_decode_prequant",
                    "if (imma_u4_try_r8_souter_dispatch(",
                    "if (false) imma_u4_c64_souter_decode_n8_kernel<1, true><<<1, 128, 0, st>>>(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);\n    if (imma_u4_try_r8_souter_dispatch(",
                ),
            ),
            (
                "SM08_helper_wrong_n8",
                "R1_HELPER_WRONG_N8",
                self._mutate_fn(
                    base,
                    "imma_u4_try_r8_souter_dispatch",
                    "imma_u4_c64_souter_decode_n8_kernel<1, true>",
                    "imma_u4_c64_souter_decode_n8_kernel<2, true>",
                ),
            ),
            (
                "SM09_helper_missing_false",
                "R1_HELPER_LAUNCH_FALSE",
                self._mutate_fn(
                    base,
                    "imma_u4_try_r8_souter_dispatch",
                    "imma_u4_c64_souter_decode_n8_kernel<1, false>",
                    "imma_u4_c64_souter_decode_n8_kernel<1, true>",
                ),
            ),
            (
                "SM10_helper_drop_nin128",
                "R1_HELPER_NIN128",
                self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "|| ((n_in & 127) != 0)", ""),
            ),
            (
                "SM11_helper_drop_npad16",
                "R1_HELPER_NPAD16",
                self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "((n_pad & 15) != 0) ||", ""),
            ),
            (
                "SM12_helper_drop_mode1_gate",
                "R1_HELPER_MODE1_GATE",
                self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "if (mode == 1 && n_pad <= 4096) return false;", ""),
            ),
            (
                "SM13_kernel_inject_shfl",
                "R1_KERNEL_NO_SHFL",
                self._mutate_fn(
                    base,
                    "imma_u4_c64_souter_decode_n8_kernel",
                    "const int lane = int(threadIdx.x);",
                    "const int lane = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, lane, 1);",
                ),
            ),
            (
                "SM14_kernel_inject_barrier",
                "R1_KERNEL_NO_BARRIER",
                self._mutate_fn(
                    base,
                    "imma_u4_c64_souter_decode_n8_kernel",
                    "wc = wn;",
                    "__syncthreads(); wc = wn;",
                ),
            ),
            (
                "SM15_call_before_u3",
                "R1_HOST_AFTER_U3",
                self._move_r8_call_before_u3(base),
            ),
            (
                "SM16_drop_env_cache",
                "R1_ENV_CACHE",
                self._mutate_fn(base, "imma_musa_u4_dense_r8_souter_mode", "static const int mode =", "const int mode ="),
            ),
        ]
        for mname, want_rule, mutated in static_mutants:
            with self.subTest(static_mutant=mname):
                self.assertNotEqual(mutated, base, f"mutant {mname} failed to mutate source")
                errs = audit_static(mutated)
                rids = {r for r, _ in errs}
                self.assertIn(want_rule, rids, f"mutant {mname} survived! errs={errs}")

        # ---- Part B: 11 live-compiled dynamic single-fault mutants ----
        def assert_r4_mode1_contract(bin_p: pathlib.Path) -> None:
            got = self._run_dispatch_map(bin_p, {ENV_R8: "1", ENV_256CTA: "1", ENV_128CTA: "1"})
            self.assertEqual(
                got["r3_n4096"], "RET=1 CNT=1 K=imma_u4_c64_prequant_256cta_rN_kernel<4> G=512 B=256 SM=0 ST=1"
            )
            self.assertEqual(
                got["r2_n8192"], "RET=1 CNT=1 K=imma_u4_c64_fw_rN_kernel<256,true,2> G=128 B=256 SM=0 ST=1"
            )
            self.assertEqual(
                got["r8_n8192"],
                "RET=1 CNT=1 K=imma_u4_c64_souter_decode_n8_kernel<1,true> G=512 B=128 SM=0 ST=1 ARG=1 NOUT=8192",
            )
            self.assertEqual(
                got["r3_n8192"],
                "RET=1 CNT=1 K=imma_u4_c64_souter_decode_n8_kernel<1,false> G=512 B=128 SM=0 ST=1 ARG=1 NOUT=8192",
            )
            self.assertEqual(
                got["pad_cross4096"],
                "RET=1 CNT=1 K=imma_u4_c64_souter_decode_n8_kernel<1,false> G=260 B=128 SM=0 ST=1 ARG=1 NOUT=4096",
            )

        # DM1: mode==1 leaks n_pad==4096 -> killed by R4 contract
        m_dm1 = self._mutate_fn(
            base, "imma_u4_try_r8_souter_dispatch", "mode == 1 && n_pad <= 4096", "mode == 1 && n_pad < 4096"
        )
        self.assertNotEqual(m_dm1, base)
        b_dm1 = self._build_host_dispatch(m_dm1, "dm1_leak_4096")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm1)

        # DM2: rows==2 hijack -> killed by R4 contract
        m_dm2 = self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "cx.rows < 3", "cx.rows < 2")
        self.assertNotEqual(m_dm2, base)
        b_dm2 = self._build_host_dispatch(m_dm2, "dm2_hijack_r2")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm2)

        # DM3: helper launches N8=2 instead of N8=1 -> killed by R4 contract
        m_dm3 = self._mutate_fn(
            base,
            "imma_u4_try_r8_souter_dispatch",
            "imma_u4_c64_souter_decode_n8_kernel<1, true>",
            "imma_u4_c64_souter_decode_n8_kernel<2, true>",
        )
        self.assertNotEqual(m_dm3, base)
        b_dm3 = self._build_host_dispatch(m_dm3, "dm3_wrong_n8")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm3)

        # DM7: helper computes wrong grid n_pad >> 5 -> killed by R4 contract
        m_dm7 = self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "n_pad >> 4", "n_pad >> 5")
        self.assertNotEqual(m_dm7, base)
        b_dm7 = self._build_host_dispatch(m_dm7, "dm7_wrong_grid")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm7)

        # DM8: helper passes n_pad instead of logical n_out -> killed by R4 argument-forwarding contract
        m_dm8 = self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "n_in, n_out, cx.rows", "n_in, n_pad, cx.rows")
        self.assertNotEqual(m_dm8, base)
        b_dm8 = self._build_host_dispatch(m_dm8, "dm8_wrong_logical_nout")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm8)

        # DM9: helper hardcodes out_scale=1.0f instead of forwarding out_scale -> killed by R4 argument contract
        m_dm9 = self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "cx.rows, out_scale);", "cx.rows, 1.0f);")
        self.assertNotEqual(m_dm9, base)
        b_dm9 = self._build_host_dispatch(m_dm9, "dm9_hardcode_outscale")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm9)

        # DM10: helper requests nonzero dynamic SMEM (256 B) -> killed by R4 SM=0 contract
        m_dm10 = self._mutate_fn(base, "imma_u4_try_r8_souter_dispatch", "<<<blocks_r8, 128, 0, st>>>", "<<<blocks_r8, 128, 256, st>>>")
        self.assertNotEqual(m_dm10, base)
        b_dm10 = self._build_host_dispatch(m_dm10, "dm10_nonzero_smem")
        with self.assertRaises(AssertionError):
            assert_r4_mode1_contract(b_dm10)

        # DM11: drop static const cache in env parser -> second read after setenv() aborts fail-closed!
        m_dm11 = self._mutate_fn(base, "imma_musa_u4_dense_r8_souter_mode", "static const int mode =", "const int mode =")
        self.assertNotEqual(m_dm11, base)
        p_dm11 = self._build_env_probe(m_dm11, "dm11_uncached_env")
        env11 = os.environ.copy()
        env11[ENV_R8] = "1"
        r_dm11 = subprocess.run([str(p_dm11)], env=env11, capture_output=True, text=True, timeout=10)
        self.assertTrue(
            is_sigabrt(r_dm11.returncode),
            f"DM11 (uncached env) expected SIGABRT on mutated second read, got rc={r_dm11.returncode}",
        )

        # DM4: rows=7 dispatched to <1, true> MUST crash with SIGSEGV on PROT_NONE guard pages
        oracle = self.tmpdir / "fiber_oracle"
        if not oracle.exists():
            oracle = self._build_kernel_oracle(base, "fiber_oracle")
        dm4_res = subprocess.run(
            [str(oracle), "--force-rows7-fixed-true"], capture_output=True, text=True, timeout=15
        )
        self.assertTrue(
            is_sigsegv(dm4_res.returncode),
            f"DM4 (rows=7 on <1,true>) expected SIGSEGV, got rc={dm4_res.returncode} err={dm4_res.stderr}",
        )

        # DM5: drop `row < logical_n_out` guard in kernel -> MUST crash with SIGSEGV on y post-guard page
        m_dm5 = self._mutate_fn(
            base,
            "imma_u4_c64_souter_decode_n8_kernel",
            "if (row < logical_n_out && col < rows)",
            "if (col < rows)",
        )
        self.assertNotEqual(m_dm5, base)
        b_dm5 = self._build_kernel_oracle(m_dm5, "dm5_drop_logical_guard")
        dm5_res = subprocess.run([str(b_dm5), "--guard-suite"], capture_output=True, text=True, timeout=20)
        self.assertTrue(
            is_sigsegv(dm5_res.returncode),
            f"DM5 (drop row<logical_n_out) expected SIGSEGV, got rc={dm5_res.returncode} err={dm5_res.stderr}",
        )

        # DM6: drop `+ bias_k` in kernel -> MUST fail 0-ULP oracle
        m_dm6 = self._mutate_fn(
            base,
            "imma_u4_c64_souter_decode_n8_kernel",
            "+ bias_k",
            "+ 0u",
        )
        self.assertNotEqual(m_dm6, base)
        b_dm6 = self._build_kernel_oracle(m_dm6, "dm6_drop_bias_k")
        dm6_res = subprocess.run([str(b_dm6)], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(dm6_res.returncode, 0, "DM6 (dropped bias_k) survived 0-ULP oracle!")
        self.assertIn("FAIL 0-ULP", dm6_res.stderr)

    # ---- Mutation helpers ----
    def _mutate_fn(self, src: str, fn_name: str, old: str, new: str) -> str:
        _, full, _ = slice_fn(src, fn_name)
        self.assertIsNotNone(full, f"cannot slice {fn_name} for mutation")
        self.assertIn(old, full, f"pattern {old!r} not found in {fn_name}")
        mutated_fn = full.replace(old, new)
        return src.replace(full, mutated_fn, 1)

    def _move_r8_call_after_256cta(self, src: str) -> str:
        _, full, _ = slice_fn(src, "imma_u4_dense_decode_prequant")
        self.assertIsNotNone(full)
        call_block = (
            "if (imma_u4_try_r8_souter_dispatch(w_u4, w_scales, w_sums, cx, y, w.n_in, w.n_out, n_pad, out_scale, st)) {\n"
            "        return true;\n"
            "    }"
        )
        m = re.search(
            r"if\s*\(\s*imma_u4_try_r8_souter_dispatch\s*\([^)]*\)\s*\)\s*\{\s*return\s+true\s*;\s*\}",
            full,
        )
        self.assertIsNotNone(m, "cannot locate r8 dispatch call block")
        without = full[: m.start()] + full[m.end() :]
        anchor = "static const bool dense_128cta_on"
        self.assertIn(anchor, without)
        moved = without.replace(anchor, call_block + "\n    " + anchor, 1)
        return src.replace(full, moved, 1)

    def _move_r8_call_before_u3(self, src: str) -> str:
        _, full, _ = slice_fn(src, "imma_u4_dense_decode_prequant")
        self.assertIsNotNone(full)
        m = re.search(
            r"if\s*\(\s*imma_u4_try_r8_souter_dispatch\s*\([^)]*\)\s*\)\s*\{\s*return\s+true\s*;\s*\}",
            full,
        )
        self.assertIsNotNone(m, "cannot locate r8 dispatch call block")
        call_block = m.group(0)
        without = full[: m.start()] + full[m.end() :]
        anchor = "if (w.is_u3)"
        self.assertIn(anchor, without)
        moved = without.replace(anchor, call_block + "\n    " + anchor, 1)
        return src.replace(full, moved, 1)


if __name__ == "__main__":
    unittest.main()
