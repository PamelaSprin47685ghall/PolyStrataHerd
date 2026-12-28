#!/usr/bin/env python3
"""
Adversarial TDD Contract & Live Verification Suite for Wave R11-C (`imma_u4_experts.hip`)
and Wave R11-D (`gdn_leap.hip`).

Ordered Requirements (N = 5, preserving precedence):
  1. R1_WO_256CTA_R16_CONTRACT_AND_ENV_FAILCLOSED
     - `imma_u4_experts.hip` defines a fail-closed HIP toggle reading
       `HERD_ROCM_DENSE_256CTA_R16`: unset / "" / "1" -> true (1); "0" -> false (0);
       any invalid value ("2", "-1", "abc", "01", "1 ") calls `std::abort()` (verified
       by live compiled `g++` subprocess probe).
     - `imma_u4_dense_decode_prequant` dispatches `imma_u4_c64_prequant_256cta_r16_kernel`
       on HIP strictly when `dense_256cta_on`, `HERD_ROCM_DENSE_256CTA_R16` enabled,
       `cx.rows in [9..16]`, `n_pad in [1024..4096]`, `(w.n_in & 511) == 0`, and
       (when the kernel vector-loads `x_u32` as `uint4*`) 16B alignment of `cx.x_u32`,
       with grid `unsigned(n_pad >> 3)` and block `256`. Out-of-range shapes (`rows > 16`,
       `n_pad > 4096`, `n_pad < 1024`, `n_in % 512 != 0`, misaligned `x_u32`) or disabled
       toggle MUST fall back cleanly to `launch_u4_c64_fw_rocm`; `rows <= 8` and
       `MUSA_DEVICE` remain isolated.
     - `imma_u4_c64_prequant_256cta_r16_kernel` enforces:
       * `__launch_bounds__(256, 4)`, LDS `sx[16 * 128]` (<= 8,192 B), 0 cross-warp `sr_a`.
       * Generalized `n_passes` derived from `n_in`/`k_u32`/`k128` (supports `n_in in {512,1024,2048,4096}`,
         NOT hardcoded to `4`).
       * `load_chunk` pads `ri >= rows` with neutral `0x80808080u`; convergent `__syncthreads()`
         guards pass swaps; 8 Wave32 warps (`k_sub = tid >> 5`) each compute 2 rows
         (`r_base = k_sub * 2`) with only `acc0, acc1`, 4-lane warp reduction, 0 end barrier.
       * 2-deep weight prefetch with strict `< k128` OOB guard (no read past last tile).
       * Epilogue checks `mr < logical_n_out`, BOTH `r_base < rows` AND `r_base + 1 < rows`,
         and applies exact `wsu << 7`, `x_sums[...] << 3`, and `uint32_t(n_in) << 10`.
  2. R2_GDN_CONV_NORM_GATES_VEC4_RSQRT
     - `gdn_leap.hip::leap_q4_conv_norm_gates_seq_body` hoists `conv_w` load OUTSIDE the
       `for (int r = 0; r < cnt; ++r)` loop as a single 128-bit `float4` vector load,
       removing 4x scalar `w[0..3]` loads.
     - On HIP (`HIP_DEVICE`), merges `g < k_heads` and `g < 2 * k_heads` into a single
       `if (g < 2 * k_heads)` reduction path, uses `rsqrtf(sq + norm_eps)` with bit-exact
       `kInvSqrtHeadDim = 0.08838834764831845f` (`0x3db504f3` == `1.0f / sqrtf(128.0f)`),
       eliminating `act / sqrtf(sq + norm_eps)` scalar division while preserving `snap_seq`,
       `past_seq`, `leap_gdn_gate_from`, `InitSkinny`, CUDA fallback, and zero MUSA-only regressions.
  3. R3_LIVE_KERNEL_EXECUTION_AND_CCT_MATRIX
     - Algorithm G parameterized CCT over:
       (a) Dispatch routing coordinates (`mode x rows x n_in x n_pad x x_u32_align x env_256cta x env_r16`),
       (b) LIVE compiled C++20 256-thread lockstep execution (with ASan/UBSan + exact-size OOB
           bounds + output canary guards) of the REAL extracted `imma_u4_c64_prequant_256cta_r16_kernel`
           from `imma_u4_experts.hip` across `n_in in {512,1024,2048,4096} x rows in {9,10,13,15,16}
           x logical_n_out in {64,65,100,117,128}` verifying 0-ULP bit-exactness and 0 OOB accesses,
       (c) LIVE compiled C++20 128-thread lockstep execution (with ASan/UBSan) of the REAL extracted
           `leap_q4_conv_norm_gates_seq_body` from `gdn_leap.hip` across `g_type in {Q,K,V} x
           cnt in {0,1,2,3} x snap in {null,nonnull} x InitSkinny in {false,true} x {normal,zero_act}`,
           verifying <= 2 ULP for Q/K and 0-ULP for V, `past_seq`, `snap_seq`, gates, and `InitSkinny`.
  4. R4_LIVE_GFX1030_ISA_GATES
     - Live `/opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 -std=c++20 --cuda-device-only -S`:
       * `imma_u4_c64_prequant_256cta_r16_kernel`:
         `vgpr <= 52, spill == 0, priv == 0, lds <= 8192, flat_all == 0,
          global_load_dwordx4 >= 1, ds_swizzle_b32 >= 4, v_dot4_u32_u8 >= 1, s_barrier <= 4`.
       * All 4 `gdn_leap` conv kernels (`seqs4`, `seqs8`, `seqs_kernel<false>`, `seqs_kernel<true>`):
         `vgpr <= 32, spill == 0, priv == 0, flat_all == 0, global_load_dwordx4 >= 1`
         with first `global_load_dwordx4` strictly hoisted BEFORE the inner loop header,
         `v_sqrt_f32 == 0, v_rsq_f32 >= 1, v_div_fmas_f32 <= 2`,
         `s_barrier <= 4` (`InitSkinny=false`) / `s_barrier <= 8` (`InitSkinny=true`).
  5. R5_ADVERSARIAL_MUTANT_KILL_MATRIX
     - 14 single-fault mutants covering every predicted DevOps shortcut across R11-C & R11-D,
       asserting 14/14 kills and 0 false positives on clean contract-compliant fixtures.

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Env toggle axis     : {unset, "", "0", "1", "-1", "2", "abc", "01", "1 "}
  - Rows axis           : {0, 8, 9, 10, 12, 13, 15, 16, 17, 33}
  - K (n_in) axis       : {512, 768, 1024, 2048, 4096}
  - N (n_pad/n_out) axis: {512, 65/128, 100/128, 117/128, 1024, 2048, 4096, 6144}
  - Alignment axis      : {aligned_16B, misaligned_4B}
  - GDN head/seq axis   : {g_type in {Q,K,V} x cnt in {0,1,2,3} x snap in {False,True} x InitSkinny in {False,True}}
  - Value regime axis   : {normal, all_zero_row, extreme_u4_u8, all_neg_signed, odd_tail_padded_out}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r11c_wo_r16_gdn_conv_test.py -v
"""

from __future__ import annotations

import math
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
LQ_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"
LQ_INC = REPO_ROOT / "features" / "leapquant-v3" / "include"
UP_ENG = REPO_ROOT / "third_party" / "upstream" / "engine"
HIP_COMPAT = UP_ENG / "include" / "strata" / "hip_compat"

SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_GDN = LQ_SRC / "gdn_leap.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_WO_256CTA_R16_CONTRACT_AND_ENV_FAILCLOSED",
    "R2_GDN_CONV_NORM_GATES_VEC4_RSQRT",
    "R3_LIVE_KERNEL_EXECUTION_AND_CCT_MATRIX",
    "R4_LIVE_GFX1030_ISA_GATES",
    "R5_ADVERSARIAL_MUTANT_KILL_MATRIX",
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

K_WO_R16 = "imma_u4_c64_prequant_256cta_r16_kernel"
FN_DENSE_PREQ = "imma_u4_dense_decode_prequant"
FN_CONV_BODY = "leap_q4_conv_norm_gates_seq_body"
ENV_WO_R16 = "HERD_ROCM_DENSE_256CTA_R16"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill: int
    priv: int
    lds: int
    flat_all: int
    flat_load_x4: int
    global_load_x4: int
    first_gload_x4_line: int
    first_inner_loop_line: int
    ds_swizzle: int
    v_dot4: int
    v_sqrt_f32: int
    v_rsq_f32: int
    v_div_fmas_f32: int
    s_barrier: int


# ---------------------------------------------------------------------------
# Comment stripper & strict 4-mode preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_def(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)|defined\s+([A-Za-z_]\w*)", repl_def, e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"(\d+)[uUlL]+", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    """Preprocess #if/#ifdef/#ifndef/#elif/#else/#endif and report any imbalance."""
    out: List[str] = []
    errs: List[str] = []
    stack: List[Tuple[bool, bool, bool, int]] = []
    for lineno, line in enumerate(src.splitlines(keepends=True), 1):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = stack[-1][2] if stack else True
                if kw == "ifdef":
                    sym = rest.split()[0] if rest else ""
                    cond = parent_act and (sym in defs)
                    stack.append((parent_act, cond, cond, lineno))
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    sym = rest.split()[0] if rest else ""
                    cond = parent_act and (sym not in defs)
                    stack.append((parent_act, cond, cond, lineno))
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = parent_act and _eval_pp_expr(rest, defs)
                    stack.append((parent_act, cond, cond, lineno))
                    out.append("\n")
                    continue
                if kw == "elif":
                    if not stack:
                        errs.append(f"L{lineno}: unmatched #elif")
                    else:
                        p_act, taken, _, orig_ln = stack.pop()
                        cond = p_act and (not taken) and _eval_pp_expr(rest, defs)
                        stack.append((p_act, taken or cond, cond, orig_ln))
                    out.append("\n")
                    continue
                if kw == "else":
                    if not stack:
                        errs.append(f"L{lineno}: unmatched #else")
                    else:
                        p_act, taken, _, orig_ln = stack.pop()
                        cond = p_act and (not taken)
                        stack.append((p_act, True, cond, orig_ln))
                    out.append("\n")
                    continue
                if kw == "endif":
                    if not stack:
                        errs.append(f"L{lineno}: unmatched #endif")
                    else:
                        stack.pop()
                    out.append("\n")
                    continue
        if not stack or stack[-1][2]:
            out.append(line)
        else:
            out.append("\n")
    for _, _, _, orig_ln in stack:
        errs.append(f"L{orig_ln}: unclosed #if/#ifdef/#ifndef")
    return "".join(out), errs


# ---------------------------------------------------------------------------
# Brace-balanced function extractor & helpers
# ---------------------------------------------------------------------------
def extract_function_def(code: str, fn_name: str) -> Optional[str]:
    """Return full function definition (signature + balanced {...} body) or None."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        line_start = code.rfind("\n", 0, m.start()) + 1
        line_head = code[line_start : m.start()].strip()
        if line_head.endswith((".", "->", "return", "if", "while", "for", "(", ",", "=", "&&", "||", "!", "?")):
            continue
        i = m.end() - 1
        depth = 0
        n = len(code)
        while i < n:
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        else:
            continue
        j = i
        while j < n and code[j] not in "{;":
            j += 1
        if j >= n or code[j] != "{":
            continue
        k = j
        bdepth = 0
        while k < n:
            if code[k] == "{":
                bdepth += 1
            elif code[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    hdr_start = line_start
                    prev_pos = line_start
                    for _ in range(4):
                        prev_nl = code.rfind("\n", 0, max(0, prev_pos - 1))
                        seg = code[prev_nl + 1 : prev_pos].strip()
                        if not seg or seg.endswith((";", "}", "{")):
                            break
                        hdr_start = prev_nl + 1
                        prev_pos = prev_nl + 1
                    return code[hdr_start : k + 1]
            k += 1
    return None


def extract_balanced_block(code: str, brace_pos: int) -> Optional[str]:
    if brace_pos < 0 or brace_pos >= len(code) or code[brace_pos] != "{":
        return None
    depth = 0
    for i in range(brace_pos, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[brace_pos : i + 1]
    return None


def extract_env_helper_for(code: str, env_name: str) -> Optional[Tuple[str, str]]:
    """Find the enclosing C++ helper function reading `env_name`."""
    for m in re.finditer(rf'std::getenv\s*\(\s*"{re.escape(env_name)}"\s*\)', code):
        pos = m.start()
        fn_pat = re.compile(
            r"(?:static\s+)?(?:inline\s+)?(?:static\s+)?(?:bool|int)\s+([A-Za-z_]\w*)\s*\(\s*\)\s*(?:noexcept\s*)?\{"
        )
        best: Optional[Tuple[str, str]] = None
        for fm in fn_pat.finditer(code, 0, pos):
            bopen = fm.end() - 1
            blk = extract_balanced_block(code, bopen)
            if blk is not None and bopen <= pos < bopen + len(blk):
                best = (fm.group(1), code[fm.start() : bopen + len(blk)])
        if best is not None:
            return best
    return None


def run_live_env_matrix_probe(
    fn_name: str,
    fn_code: str,
    cases: Sequence[Tuple[Dict[str, Optional[str]], Optional[int], bool]],
) -> List[str]:
    """Compile extracted env helper with g++ and test every (env, expected_val, expect_abort) row."""
    gxx = shutil.which("g++")
    if not gxx:
        return ["g++ not found on PATH; cannot execute live fail-closed env probe"]
    wrapper = (
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <cstring>\n"
        f"{fn_code}\n"
        "int main() {\n"
        f"    const int v = static_cast<int>({fn_name}());\n"
        '    std::printf("%d\\n", v);\n'
        "    return 0;\n"
        "}\n"
    )
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r11c_env_probe_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(wrapper, encoding="utf-8")
        comp = subprocess.run(
            [gxx, "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            return [f"Failed to compile env probe for {fn_name}:\n{comp.stderr}"]
        for env_map, expected_val, expect_abort in cases:
            run_env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
            for k, v in env_map.items():
                if v is None:
                    run_env.pop(k, None)
                else:
                    run_env[k] = v
            res = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, timeout=10)
            aborted = (res.returncode == -signal.SIGABRT) or (res.returncode == 128 + signal.SIGABRT)
            if expect_abort:
                if not aborted:
                    errs.append(
                        f"{fn_name}({env_map}): expected SIGABRT, got rc={res.returncode}, "
                        f"stdout={res.stdout!r}, stderr={res.stderr!r}"
                    )
            else:
                if res.returncode != 0:
                    errs.append(
                        f"{fn_name}({env_map}): expected rc=0 (val={expected_val}), "
                        f"got rc={res.returncode}, stderr={res.stderr!r}"
                    )
                else:
                    try:
                        got = int(res.stdout.strip())
                    except ValueError:
                        errs.append(f"{fn_name}({env_map}): non-int stdout {res.stdout!r}")
                        continue
                    if expected_val is not None and got != expected_val:
                        errs.append(f"{fn_name}({env_map}): returned {got}, expected {expected_val}")
    return errs


# ---------------------------------------------------------------------------
# R1 Auditor: imma_u4_experts.hip (`256cta_r16` + env toggle + dispatch)
# ---------------------------------------------------------------------------
def audit_r1_wo_256cta_r16(src_u4: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src_u4)

    views: Dict[str, str] = {}
    for mname, defs in MODES.items():
        pp, errs = preprocess_mode(clean, defs)
        if errs:
            findings.append(Finding("R1_PP_IMBALANCE", f"{mname}: {errs[0]}"))
        views[mname] = pp

    hip_dev = views["HIP_DEVICE"]
    hip_host = views["HIP_CXX_HOST"]
    musa_dev = views["MUSA_DEVICE"]

    env_info = extract_env_helper_for(hip_host, ENV_WO_R16)
    if env_info is None:
        findings.append(
            Finding("R1_ENV_HELPER_MISSING", f"No helper reading {ENV_WO_R16} found in HIP_CXX_HOST")
        )
    else:
        env_fn_name, env_fn_code = env_info
        if "std::abort" not in env_fn_code and "abort(" not in env_fn_code:
            findings.append(
                Finding("R1_ENV_NOT_FAILCLOSED", f"{env_fn_name} lacks abort() on invalid {ENV_WO_R16}")
            )
    else_env_name = env_info[0] if env_info else None

    kdef = extract_function_def(hip_dev, K_WO_R16)
    kernel_vec_loads_xu32 = False
    if kdef is None:
        findings.append(Finding("R1_KERNEL_MISSING", f"{K_WO_R16} not defined under HIP_DEVICE"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kdef):
            findings.append(Finding("R1_LAUNCH_BOUNDS", f"{K_WO_R16} must specify __launch_bounds__(256, 4)"))

        has_sx_8k = bool(
            re.search(
                r"__shared__\s+(?:unsigned\s+int|uint32_t)\s+\w+\s*\[\s*(?:16\s*\*\s*128|128\s*\*\s*16|2048)\s*\]",
                kdef,
            )
            or re.search(
                r"__shared__\s+(?:unsigned\s+int|uint32_t)\s+\w+\s*\[\s*16\s*\]\s*\[\s*128\s*\]",
                kdef,
            )
        )
        if not has_sx_8k:
            findings.append(
                Finding("R1_LDS_LAYOUT", f"{K_WO_R16} must allocate 8 KiB __shared__ uint32_t sx[16 * 128]")
            )
        if re.search(r"\bsr_a\b|\bs_red\b|\bsred\b", kdef):
            findings.append(
                Finding("R1_NO_CROSS_WARP_SR", f"{K_WO_R16} must NOT allocate cross-warp reduction scratch (sr_a)")
            )

        has_gen_passes = bool(
            re.search(
                r"\bn_passes\s*=\s*(?:k_u32\s*(?:/\s*128|>>\s*7)|n_in\s*(?:/\s*512|>>\s*9)|k128\s*(?:/\s*4|>>\s*2))",
                kdef,
            )
            or re.search(
                r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*\(?\s*(?:k_u32\s*(?:/\s*128|>>\s*7)|n_in\s*(?:/\s*512|>>\s*9)|k128\s*(?:/\s*4|>>\s*2))",
                kdef,
            )
        )
        if not has_gen_passes:
            findings.append(
                Finding(
                    "R1_N_PASSES_GENERALIZED",
                    f"{K_WO_R16} must derive n_passes from n_in/k_u32/k128 (not hardcode 4)",
                )
            )

        if not (re.search(r"\b\w+\s*<\s*rows\b", kdef) and "0x80808080" in kdef):
            findings.append(
                Finding("R1_OOB_ROW_NEUTRAL_FILL", f"{K_WO_R16} load_chunk must pad ri >= rows with 0x80808080u")
            )

        kernel_vec_loads_xu32 = bool(
            re.search(r"reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>\s*\(\s*x_u32\b", kdef)
        )

        has_warp_2row = bool(
            re.search(r"(?:k_sub|warp)\s*=\s*tid\s*>>\s*5", kdef)
            and re.search(r"r_base\s*=\s*(?:k_sub|warp)\s*(?:\*\s*2|<<\s*1)", kdef)
        ) or bool(re.search(r"r_base\s*=\s*\(\s*tid\s*>>\s*5\s*\)\s*(?:\*\s*2|<<\s*1)", kdef))
        if not has_warp_2row:
            findings.append(
                Finding("R1_WARP_2ROW_MAP", f"{K_WO_R16} must map 8 warps (tid >> 5) to r_base = warp * 2")
            )
        if re.search(r"\bacc2\b|\bacc3\b|\bacc\[", kdef):
            findings.append(
                Finding("R1_ONLY_TWO_ACCS", f"{K_WO_R16} must use only 2 accumulators (acc0, acc1)")
            )

        has_pref_guard = bool(
            re.search(r"<\s*k128\s*\)\s*\?\s*wp\s*\[", kdef)
            or re.search(r"if\s*\([^)]*<\s*k128[^)]*\)[^{;]*wp\s*\[", kdef)
            or re.search(r"if\s*\([^)]*<\s*n_passes[^)]*\)[^{;]*wp", kdef)
        )
        if not has_pref_guard:
            findings.append(
                Finding("R1_PREFETCH_OOB_GUARD", f"{K_WO_R16} 2-deep weight prefetch missing strict < k128 OOB guard")
            )
        if not re.search(r"\bwv_nxt\b|\bw_nxt\b", kdef):
            findings.append(Finding("R1_PREFETCH_VAR_MISSING", f"{K_WO_R16} lacks 2-deep prefetch register (wv_nxt/w_nxt)"))

        if len(re.findall(r"__syncthreads\s*\(\s*\)", kdef)) < 3:
            findings.append(
                Finding(
                    "R1_PASS_SWAP_BARRIERS",
                    f"{K_WO_R16} must have initial load barrier + 2 pass-swap barriers (found < 3)",
                )
            )

        has_red4 = bool(
            (
                re.search(r"__shfl_xor_sync\s*\([^,]+,\s*acc0\s*,\s*1\s*\)", kdef)
                and re.search(r"__shfl_xor_sync\s*\([^,]+,\s*acc0\s*,\s*2\s*\)", kdef)
                and re.search(r"__shfl_xor_sync\s*\([^,]+,\s*acc1\s*,\s*1\s*\)", kdef)
                and re.search(r"__shfl_xor_sync\s*\([^,]+,\s*acc1\s*,\s*2\s*\)", kdef)
            )
            or re.search(r"u4_reduce4_u32_pair_smem\s*\(\s*acc0\s*,\s*acc1", kdef)
        )
        if not has_red4:
            findings.append(Finding("R1_REDUCE4_MISSING", f"{K_WO_R16} missing 4-lane warp reduction on acc0 & acc1"))

        m_epi = re.search(r"if\s*\(\s*k4\s*==\s*0\s*\)", kdef)
        if not m_epi:
            findings.append(Finding("R1_EPILOGUE_K4_MISSING", f"{K_WO_R16} missing `if (k4 == 0)` epilogue"))
        else:
            epi = kdef[m_epi.start() :]
            if "__syncthreads" in epi:
                findings.append(Finding("R1_EPILOGUE_NO_BARRIER", f"{K_WO_R16} must have 0 __syncthreads() in epilogue"))
            if not re.search(r"\bmr\s*<\s*logical_n_out\b", epi):
                findings.append(Finding("R1_EPILOGUE_MR_GUARD", f"{K_WO_R16} epilogue missing `mr < logical_n_out`"))
            if not re.search(r"\br_base\s*(?:\+\s*0\s*)?<\s*rows\b", epi):
                findings.append(Finding("R1_EPILOGUE_R0_GUARD", f"{K_WO_R16} epilogue missing `r_base < rows` guard"))
            if not re.search(r"\br_base\s*\+\s*1\s*<\s*rows\b", epi):
                findings.append(
                    Finding(
                        "R1_EPILOGUE_R1_GUARD",
                        f"{K_WO_R16} epilogue missing `r_base + 1 < rows` guard (odd rows 9/11/13/15 OOB write!)",
                    )
                )
            has_bias10 = bool(
                re.search(r"(?:uint32_t|unsigned)\s*\(\s*n_in\s*\)\s*<<\s*10", epi)
                or re.search(r"static_cast<\s*(?:uint32_t|unsigned)\s*>\s*\(\s*n_in\s*\)\s*<<\s*10", epi)
            )
            if not has_bias10:
                findings.append(
                    Finding(
                        "R1_EPILOGUE_BIAS_EXACT",
                        f"{K_WO_R16} epilogue must compute `bias = uint32_t(n_in) << 10` (not hardcoded K or wrong shift)",
                    )
                )
            if not re.search(r"<<\s*7\b", epi):
                findings.append(Finding("R1_EPILOGUE_WSUM_SHIFT", f"{K_WO_R16} epilogue missing `wsu << 7`"))
            if not re.search(r"x_sums\s*\[[^\]]+\]\s*<<\s*3\b", epi):
                findings.append(Finding("R1_EPILOGUE_XSUM_SHIFT", f"{K_WO_R16} epilogue missing `x_sums[...] << 3`"))

    disp_hip = extract_function_def(hip_host, FN_DENSE_PREQ)
    if disp_hip is None:
        findings.append(Finding("R1_DISPATCH_MISSING", f"{FN_DENSE_PREQ} missing in HIP_CXX_HOST"))
    else:
        if "imma_u4_c64_prequant_256cta_rN_kernel<8>" not in disp_hip:
            findings.append(Finding("R1_PRESERVE_R8_PATH", f"{FN_DENSE_PREQ} lost rows<=8 256cta_rN<8> path"))
        if "launch_u4_c64_fw_rocm(" not in disp_hip:
            findings.append(Finding("R1_PRESERVE_FW_ROCM", f"{FN_DENSE_PREQ} lost launch_u4_c64_fw_rocm fallback"))

        m_call = re.search(rf"{K_WO_R16}\s*<<<\s*([^,]+),\s*256\s*,\s*0\s*,\s*st\s*>>>", disp_hip)
        if not m_call:
            findings.append(
                Finding("R1_DISPATCH_LAUNCH_MISSING", f"{FN_DENSE_PREQ} does not launch {K_WO_R16}<<<..., 256, 0, st>>>")
            )
        else:
            pre_ctx = disp_hip[max(0, m_call.start() - 520) : m_call.start()]
            if_matches = list(re.finditer(r"\bif\s*\(", pre_ctx))
            cond = ""
            if if_matches:
                p0 = if_matches[-1].end() - 1
                depth = 0
                for idx in range(p0, len(pre_ctx)):
                    if pre_ctx[idx] == "(":
                        depth += 1
                    elif pre_ctx[idx] == ")":
                        depth -= 1
                        if depth == 0:
                            cond = pre_ctx[p0 + 1 : idx]
                            break
            checks = [
                ("R1_GATE_256CTA_ON", r"\bdense_256cta_on\b", "must honor dense_256cta_on"),
                (
                    "R1_GATE_ENV_HELPER",
                    re.escape(else_env_name) if else_env_name else r"dense_256cta_r16",
                    f"must gate on {ENV_WO_R16} helper",
                ),
                ("R1_GATE_ROWS_LO", r"\bcx\.rows\s*>=\s*9\b|\bcx\.rows\s*>\s*8\b", "must require cx.rows >= 9"),
                ("R1_GATE_ROWS_HI", r"\bcx\.rows\s*<=\s*16\b|\bcx\.rows\s*<\s*17\b", "must cap cx.rows <= 16"),
                ("R1_GATE_NPAD_LO", r"\bn_pad\s*>=\s*1024\b", "must require n_pad >= 1024"),
                ("R1_GATE_NPAD_HI", r"\bn_pad\s*<=\s*4096\b", "must cap n_pad <= 4096"),
                (
                    "R1_GATE_NIN_MOD512",
                    r"\(\s*w\.n_in\s*&\s*511\s*\)\s*==\s*0|\bw\.n_in\s*%\s*512\s*==\s*0",
                    "must require (w.n_in & 511) == 0",
                ),
            ]
            if kernel_vec_loads_xu32:
                checks.append(
                    (
                        "R1_GATE_XU32_ALIGN16",
                        r"reinterpret_cast\s*<\s*(?:std::)?uintptr_t\s*>\s*\(\s*cx\.x_u32\s*\)\s*(?:&\s*15u?|%\s*16u?)\s*\)\s*==\s*0u?",
                        "kernel casts x_u32 to uint4* so dispatch MUST guard 16B alignment of cx.x_u32",
                    )
                )
            for rule_id, pat, msg in checks:
                if not re.search(pat, cond):
                    findings.append(Finding(rule_id, f"{FN_DENSE_PREQ} R16 guard ({msg}); cond=`{cond.strip()}`"))
            grid_arg = m_call.group(1).strip()
            block_ctx = pre_ctx[if_matches[-1].start() :] if if_matches else pre_ctx
            if not (
                re.search(r"n_pad\s*(?:>>\s*3|/\s*8)", grid_arg)
                or re.search(rf"\b{re.escape(grid_arg)}\s*=\s*(?:unsigned\s*\()?\s*n_pad\s*(?:>>\s*3|/\s*8)", block_ctx)
            ):
                findings.append(Finding("R1_GATE_GRID_NPAD8", f"{K_WO_R16} grid must be n_pad >> 3; got `{grid_arg}`"))

    disp_musa = extract_function_def(musa_dev, FN_DENSE_PREQ)
    if disp_musa and K_WO_R16 in disp_musa:
        findings.append(Finding("R1_MUSA_LEAK", f"{K_WO_R16} leaked into MUSA_DEVICE dispatch"))

    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: gdn_leap.hip (`conv_norm_gates_seq_body` float4 hoist + rsqrtf)
# ---------------------------------------------------------------------------
def audit_r2_gdn_conv_vec4_rsqrt(src_gdn: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src_gdn)

    views: Dict[str, str] = {}
    for mname, defs in MODES.items():
        pp, errs = preprocess_mode(clean, defs)
        if errs:
            findings.append(Finding("R2_PP_IMBALANCE", f"{mname}: {errs[0]}"))
        views[mname] = pp

    hip_dev = views["HIP_DEVICE"]
    cuda_host = views["CUDA_CXX_HOST"]

    body = extract_function_def(hip_dev, FN_CONV_BODY)
    if body is None:
        findings.append(Finding("R2_BODY_MISSING", f"{FN_CONV_BODY} not found in HIP_DEVICE"))
        return findings

    m_loop = re.search(r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*cnt\s*;\s*\+\+r\s*\)\s*\{", body)
    if not m_loop:
        findings.append(Finding("R2_LOOP_MISSING", f"{FN_CONV_BODY} missing `for (int r = 0; r < cnt; ++r)` loop"))
        return findings
    pre_loop = body[: m_loop.start()]
    loop_blk = extract_balanced_block(body, m_loop.end() - 1) or ""
    post_loop = body[m_loop.end() - 1 + len(loop_blk) :]

    # Accept either `reinterpret_cast<const float4*>(conv_w)[c]` or `*reinterpret_cast<const float4*>(conv_w + 4*c)`
    f4_pat = (
        r"const\s+float4\s+(\w+)\s*=\s*(?:"
        r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*conv_w\s*\)\s*\[\s*c\s*\]"
        r"|\*\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*conv_w\s*\+\s*(?:(?:std::)?size_t\s*\(\s*4\s*\)|4)\s*\*\s*c\s*\)"
        r")\s*;"
    )
    m_w4 = re.search(f4_pat, pre_loop)
    if not m_w4:
        if re.search(f4_pat, loop_blk):
            findings.append(
                Finding(
                    "R2_CONVW_HOIST_OUTSIDE_LOOP",
                    "float4 conv_w load is inside `for (int r = 0; r < cnt; ++r)` — must be hoisted outside loop",
                )
            )
        else:
            findings.append(
                Finding(
                    "R2_CONVW_FLOAT4_MISSING",
                    f"{FN_CONV_BODY} must hoist `const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];`",
                )
            )
    else:
        w4_var = m_w4.group(1)
        for comp in ("x", "y", "z", "w"):
            if not re.search(rf"\b{re.escape(w4_var)}\.{comp}\b", loop_blk):
                findings.append(Finding("R2_CONVW_FLOAT4_UNUSED", f"Hoisted {w4_var}.{comp} not used in conv loop"))

    if re.search(r"const\s+float\s*\*\s*\w+\s*=\s*conv_w\s*\+", body) or re.search(r"\bw\s*\[\s*3\s*\]", loop_blk):
        findings.append(Finding("R2_CONVW_SCALAR_RESIDUAL", "4x scalar conv_w read `w[0..3]` still present"))

    if re.search(r"\bact\s*/\s*sqrtf\s*\(", loop_blk) or re.search(r"/\s*sqrtf\s*\(\s*sq\s*\+\s*norm_eps\s*\)", loop_blk):
        findings.append(
            Finding("R2_SCALAR_DIV_SQRTF_PRESENT", "HIP path still uses `act / sqrtf(sq + norm_eps)` scalar division")
        )
    if not re.search(r"\brsqrtf\s*\(\s*sq\s*\+\s*norm_eps\s*\)", loop_blk):
        findings.append(Finding("R2_RSQRTF_MISSING", "HIP path must use `rsqrtf(sq + norm_eps)`"))

    bsum_calls = re.findall(r"\bblock_sum_128\s*\(", loop_blk)
    if len(bsum_calls) > 1:
        findings.append(
            Finding(
                "R2_DUPLICATE_BLOCK_SUM",
                f"Found {len(bsum_calls)} calls to block_sum_128 in HIP loop; Q and K branches must be merged into `if (g < 2 * k_heads)`",
            )
        )
    if not re.search(r"\bif\s*\(\s*g\s*<\s*2\s*\*\s*k_heads\s*\)", loop_blk):
        findings.append(
            Finding("R2_MERGED_QK_BRANCH_MISSING", "HIP loop must merge Q/K under `if (g < 2 * k_heads)`")
        )

    expected_bits = struct.unpack("<I", struct.pack("<f", 1.0 / math.sqrt(128.0)))[0]
    m_const = re.search(r"kInvSqrtHeadDim\s*=\s*([0-9.eE+-]+)f?\s*;", loop_blk) or re.search(
        r"kInvSqrtHeadDim\s*=\s*([0-9.eE+-]+)f?\s*;", pre_loop
    )
    if m_const is None:
        findings.append(
            Finding("R2_INV_SQRT_CONST_MISSING", "HIP path must define bit-exact `kInvSqrtHeadDim` constant")
        )
    else:
        val = float(m_const.group(1))
        got_bits = struct.unpack("<I", struct.pack("<f", val))[0]
        if got_bits != expected_bits:
            findings.append(
                Finding(
                    "R2_INV_SQRT_CONST_INEXACT",
                    f"kInvSqrtHeadDim={m_const.group(1)} has float32 bits 0x{got_bits:08x}, "
                    f"expected bit-exact 0x{expected_bits:08x} (0.08838834764831845f)",
                )
            )
        if not re.search(r"if\s*\(\s*g\s*<\s*k_heads\s*\)[^{;]*kInvSqrtHeadDim", loop_blk):
            findings.append(
                Finding("R2_INV_SQRT_CONST_NOT_APPLIED_TO_Q", "kInvSqrtHeadDim must scale Q (`g < k_heads`) only")
            )

    if not re.search(r"if\s*\(\s*r\s*==\s*0\s*&&\s*snap_seq\s*\)", loop_blk):
        findings.append(Finding("R2_SNAP_SEQ_MISSING", "r == 0 && snap_seq snapshot update must be preserved"))
    if not (re.search(r"p\s*\[\s*0\s*\]\s*=\s*s0", post_loop) and re.search(r"p\s*\[\s*2\s*\]\s*=\s*s2", post_loop)):
        findings.append(Finding("R2_PAST_WRITEBACK_MISSING", "past_seq state writeback `p[0..2] = s0..s2` missing"))
    if "leap_gdn_gate_from(" not in loop_blk:
        findings.append(Finding("R2_GATE_PATH_MISSING", "V-head `leap_gdn_gate_from(...)` call missing"))
    if "if constexpr (InitSkinny)" not in post_loop:
        findings.append(Finding("R2_INIT_SKINNY_MISSING", "`if constexpr (InitSkinny)` path missing"))
    if re.search(r"\bZERO_SHFL\b", body) or re.search(r"SKIP_L2_NORM\s*=\s*true\b", body):
        findings.append(Finding("R2_MUSA_ONLY_REGRESSION", "MUSA-only ZERO_SHFL or default-true SKIP_L2_NORM must not enter ROCm body"))

    # Verify CUDA_CXX_HOST fallback keeps exact sqrtf path (non-HIP/MUSA untouched)
    cuda_body = extract_function_def(cuda_host, FN_CONV_BODY)
    if cuda_body and "sqrtf(sq + norm_eps)" not in cuda_body:
        findings.append(Finding("R2_CUDA_FALLBACK_BROKEN", "Non-HIP/MUSA path lost sqrtf(sq + norm_eps) fallback"))

    return findings


# ---------------------------------------------------------------------------
# Live C++20 Real-Kernel Execution Harnesses (R3: 256-thread U4 & 128-thread GDN)
# ---------------------------------------------------------------------------
def _compile_and_run_cpp(cpp_source: str, prefix: str, use_sanitizers: bool = True) -> Tuple[int, str, str]:
    gxx = shutil.which("g++")
    if not gxx:
        return -1, "", "g++ not found on PATH"
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        src_p = Path(td) / "harness.cpp"
        bin_p = Path(td) / "harness"
        src_p.write_text(cpp_source, encoding="utf-8")
        san_flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if use_sanitizers else []
        cmd = [gxx, "-std=c++20", "-O2", "-pthread", *san_flags, str(src_p), "-o", str(bin_p)]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if comp.returncode != 0 and use_sanitizers:
            # Fallback without sanitizers only if libasan/libubsan is unavailable on host
            cmd = [gxx, "-std=c++20", "-O2", "-pthread", str(src_p), "-o", str(bin_p)]
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if comp.returncode != 0:
            return -2, comp.stdout, f"Compilation failed:\n{comp.stderr}"
        run_env = dict(os.environ)
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        res = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, timeout=60)
        return res.returncode, res.stdout, res.stderr


def run_live_wo_r16_kernel_tests(hip_dev_u4: str) -> Tuple[bool, str]:
    """
    Extract the REAL `imma_u4_c64_prequant_256cta_r16_kernel` from `imma_u4_experts.hip`,
    compile it with g++ (-fsanitize=address,undefined -pthread) on top of a true 256-thread
    C++20 std::barrier lockstep CTA/Wave32 runtime, and assert 0-ULP bit-exact output &
    zero OOB reads/writes across adversarial (n_in, rows, logical_n_out, regime) coordinates.
    """
    kdef = extract_function_def(hip_dev_u4, K_WO_R16)
    if kdef is None:
        return False, f"Cannot extract {K_WO_R16} from HIP_DEVICE view"

    # Strip CUDA/HIP qualifiers for host C++20 compilation while preserving EVERY line of logic verbatim
    kdef_host = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", kdef)
    kdef_host = re.sub(r"\b__global__\b", "", kdef_host)
    kdef_host = re.sub(r"\b__restrict__\b", "", kdef_host)
    kdef_host = re.sub(r"\b__shared__\b", "static", kdef_host)

    harness = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct Dim3 { unsigned x, y, z; };
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return uint4{a, b, c, d};
}

static std::barrier<>* g_cta_bar = nullptr;
static std::barrier<>* g_warp_bars[8] = {};
static uint32_t g_shfl_buf[8][32];

static inline void __syncthreads() { g_cta_bar->arrive_and_wait(); }

static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    uint32_t acc = c;
    for (int sh = 0; sh < 32; sh += 8) {
        acc += ((a >> sh) & 0xFFu) * ((b >> sh) & 0xFFu);
    }
    return acc;
}

static inline unsigned int __shfl_xor_sync(unsigned int /*mask*/, unsigned int val, int lane_mask) {
    const int warp = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    g_shfl_buf[warp][lane] = val;
    g_warp_bars[warp]->arrive_and_wait();
    const unsigned int out = g_shfl_buf[warp][lane ^ lane_mask];
    g_warp_bars[warp]->arrive_and_wait();
    return out;
}

// === BEGIN VERBATIM EXTRACTED REAL KERNEL FROM imma_u4_experts.hip ===
""" + kdef_host + r"""
// === END VERBATIM EXTRACTED REAL KERNEL ===

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

struct CaseSpec {
    const char* tag;
    int rows;
    int n_in;
    int logical_n_out;
    int n_pad;
    int regime; // 0=normal, 1=zero_rows, 2=extreme_u4u8, 3=all_neg_signed
    float out_scale;
};

static bool run_case(const CaseSpec& cs, std::mt19937& rng) {
    const int k128 = cs.n_in >> 7;
    const int k_u32 = cs.n_in >> 2;
    const int nb64 = cs.n_pad >> 6;
    std::uniform_int_distribution<int> du4(0, 15);
    std::uniform_int_distribution<int> du8(1, 255);
    std::uniform_real_distribution<float> dsc(0.01f, 0.25f);

    std::vector<std::vector<uint8_t>> w_rows(cs.n_pad, std::vector<uint8_t>(cs.n_in, 0));
    std::vector<uint32_t> w_sums(cs.n_pad, 0);
    std::vector<float> w_scales(cs.n_pad, 0.0f);
    for (int mr = 0; mr < cs.n_pad; ++mr) {
        uint32_t s = 0;
        for (int k = 0; k < cs.n_in; ++k) {
            uint8_t u = 0;
            if (cs.regime == 2 && (mr % 3 == 0)) u = (k & 1) ? 15u : 0u;
            else if (cs.regime == 3) u = (mr & 1) ? 0u : 15u;
            else u = uint8_t(du4(rng));
            w_rows[mr][k] = u;
            s += u;
        }
        w_sums[mr] = s;
        w_scales[mr] = dsc(rng);
    }

    // Exact-size allocation for ASan OOB-prefetch trapping!
    std::vector<uint4> w_packed(size_t(nb64) * size_t(k128) * 256u);
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            const size_t base = (size_t(b64) * size_t(k128) + size_t(kt)) * 256u;
            for (int l = 0; l < 256; ++l) {
                const int mr = b64 * 64 + (l >> 2);
                const int k4 = l & 3;
                uint32_t words[4] = {};
                for (int wi = 0; wi < 4; ++wi) {
                    const int lo_u32 = kt * 32 + wi * 8 + k4;
                    const int hi_u32 = lo_u32 + 4;
                    uint32_t ww = 0;
                    for (int bi = 0; bi < 4; ++bi) {
                        uint32_t lo_nib = w_rows[mr][lo_u32 * 4 + bi] & 0xFu;
                        uint32_t hi_nib = w_rows[mr][hi_u32 * 4 + bi] & 0xFu;
                        ww |= ((lo_nib | (hi_nib << 4)) << (bi * 8));
                    }
                    words[wi] = ww;
                }
                w_packed[base + l] = uint4{words[0], words[1], words[2], words[3]};
            }
        }
    }

    // 16B-aligned EXACT-size allocation for x_u32 (ASan traps any ri >= rows read!)
    const size_t x_words = size_t(cs.rows) * size_t(k_u32);
    uint32_t* x_u32 = static_cast<uint32_t*>(std::aligned_alloc(16, x_words * sizeof(uint32_t)));
    if (!x_u32) std::abort();
    std::vector<std::vector<uint8_t>> x_bytes(cs.rows, std::vector<uint8_t>(cs.n_in, 0));
    std::vector<float> x_scales(cs.rows, 0.0f);
    std::vector<uint32_t> x_sums(cs.rows, 0);
    for (int r = 0; r < cs.rows; ++r) {
        uint32_t s = 0;
        for (int k = 0; k < cs.n_in; ++k) {
            uint8_t xb = 128;
            if (cs.regime == 1 && (r == 0 || r == cs.rows - 1)) xb = 128;
            else if (cs.regime == 2 && r == cs.rows - 1) xb = (k % 5 == 0) ? 255u : 1u;
            else if (cs.regime == 3) xb = 1u;
            else xb = uint8_t(du8(rng));
            x_bytes[r][k] = xb;
            s += xb;
        }
        x_sums[r] = s;
        x_scales[r] = (cs.regime == 1 && (r == 0 || r == cs.rows - 1)) ? 0.0f : dsc(rng);
        for (int wi = 0; wi < k_u32; ++wi) {
            x_u32[size_t(r) * size_t(k_u32) + size_t(wi)] =
                uint32_t(x_bytes[r][4 * wi + 0]) |
                (uint32_t(x_bytes[r][4 * wi + 1]) << 8) |
                (uint32_t(x_bytes[r][4 * wi + 2]) << 16) |
                (uint32_t(x_bytes[r][4 * wi + 3]) << 24);
        }
    }

    // Canary-guarded output buffer
    const float kCanary = -987654.25f;
    const size_t y_logical = size_t(cs.rows) * size_t(cs.logical_n_out);
    const size_t y_total = 16u * size_t(cs.n_pad) + 64u;
    std::vector<float> y(y_total, kCanary);

    std::barrier<> cta_bar(256);
    std::barrier<> w0(32), w1(32), w2(32), w3(32), w4(32), w5(32), w6(32), w7(32);
    g_cta_bar = &cta_bar;
    g_warp_bars[0] = &w0; g_warp_bars[1] = &w1; g_warp_bars[2] = &w2; g_warp_bars[3] = &w3;
    g_warp_bars[4] = &w4; g_warp_bars[5] = &w5; g_warp_bars[6] = &w6; g_warp_bars[7] = &w7;

    const unsigned blocks8 = unsigned(cs.n_pad >> 3);
    for (unsigned b8 = 0; b8 < blocks8; ++b8) {
        std::vector<std::thread> ths;
        ths.reserve(256);
        for (unsigned tid = 0; tid < 256; ++tid) {
            ths.emplace_back([&, b8, tid]() {
                blockIdx = Dim3{b8, 0, 0};
                threadIdx = Dim3{tid, 0, 0};
                imma_u4_c64_prequant_256cta_r16_kernel(
                    w_packed.data(), w_scales.data(), w_sums.data(),
                    x_u32, x_scales.data(), x_sums.data(),
                    y.data(), cs.n_in, cs.logical_n_out, cs.rows, cs.out_scale);
            });
        }
        for (auto& t : ths) t.join();
    }

    std::free(x_u32);

    // 1. Canary check: zero OOB writes beyond y_logical
    for (size_t i = y_logical; i < y_total; ++i) {
        if (f32_bits(y[i]) != f32_bits(kCanary)) {
            std::fprintf(stderr, "[%s] OOB WRITE at y[%zu] = %g\n", cs.tag, i, y[i]);
            return false;
        }
    }

    // 2. 0-ULP bit-exact verification against exact signed integer dot product
    for (int r = 0; r < cs.rows; ++r) {
        for (int mr = 0; mr < cs.logical_n_out; ++mr) {
            int64_t sdot = 0;
            for (int k = 0; k < cs.n_in; ++k) {
                sdot += int64_t(int(w_rows[mr][k]) - 8) * int64_t(int(x_bytes[r][k]) - 128);
            }
            const float ws = w_scales[mr] * cs.out_scale;
            const float ref = float(int32_t(sdot)) * (ws * x_scales[r]);
            const float got = y[size_t(r) * size_t(cs.logical_n_out) + size_t(mr)];
            if (f32_bits(got) != f32_bits(ref)) {
                std::fprintf(stderr, "[%s] MISMATCH r=%d mr=%d: got=%.8g (0x%08x) ref=%.8g (0x%08x) sdot=%lld\n",
                             cs.tag, r, mr, got, f32_bits(got), ref, f32_bits(ref), (long long)sdot);
                return false;
            }
        }
    }
    std::printf("PASS %s (rows=%d n_in=%d n_out=%d n_pad=%d)\n",
                cs.tag, cs.rows, cs.n_in, cs.logical_n_out, cs.n_pad);
    return true;
}

int main() {
    std::mt19937 rng(20261216u);
    const CaseSpec cases[] = {
        {"n512_r9_nout100_odd_1pass",   9,  512, 100, 128, 0,  0.75f},
        {"n1024_r10_nout128_zero_neg", 10, 1024, 128, 128, 1, -0.50f},
        {"n2048_r13_nout117_extreme",  13, 2048, 117, 128, 2,  0.625f},
        {"n2048_r15_nout65_b64_edge",  15, 2048,  65, 128, 0,  1.00f},
        {"n4096_r16_nout64_8passes",   16, 4096,  64,  64, 0,  0.375f},
        {"n2048_r16_nout128_all_neg",  16, 2048, 128, 128, 3,  0.875f},
    };
    for (const auto& c : cases) {
        if (!run_case(c, rng)) return 1;
    }
    return 0;
}
"""
    rc, out, err = _compile_and_run_cpp(harness, prefix="r11c_live_u4_", use_sanitizers=True)
    if rc != 0:
        return False, f"rc={rc}\nstdout:\n{out}\nstderr:\n{err}"
    return True, out


def run_live_gdn_conv_kernel_tests(hip_dev_gdn: str) -> Tuple[bool, str]:
    """
    Extract the REAL `leap_q4_conv_norm_gates_seq_body` from `gdn_leap.hip`, compile it
    with g++ (-fsanitize=address,undefined -pthread) on top of a true 128-thread C++20
    std::barrier runtime, and test Q/K/V, cnt in {0,1,2,3}, snap_seq in {null,nonnull},
    zero activations, and InitSkinny in {false,true}.
    """
    bdef = extract_function_def(hip_dev_gdn, FN_CONV_BODY)
    if bdef is None:
        return False, f"Cannot extract {FN_CONV_BODY} from HIP_DEVICE view"

    bdef_host = re.sub(r"\b__device__\b|\b__forceinline__\b|\b__restrict__\b", "", bdef)
    bdef_host = re.sub(r"\b__shared__\b", "static", bdef_host)

    harness = r"""
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct Dim3 { unsigned x, y, z; };
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

struct alignas(16) float4 { float x, y, z, w; };

static constexpr int kHeadDim = 128;
static constexpr int kGroupsPerRow = 4;
static constexpr unsigned kPackMagic = 0x4C513450u;

struct PackHeader { unsigned magic, flags, rank; };
struct PackedHead {
    PackHeader hdr;
    uint16_t smooth[2][kHeadDim];
    uint16_t group_scale[kHeadDim][kGroupsPerRow];
};
static constexpr std::size_t kPackedHeadFloats = (sizeof(PackedHead) + sizeof(float) - 1) / sizeof(float);

static std::barrier<>* g_cta_bar = nullptr;
static float g_red_buf[128];

static inline float dev_sigmoid(float y) { return 1.0f / (1.0f + std::exp(-y)); }
static inline float qa_sim_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf(x) qa_sim_rsqrtf(x)
static inline uint16_t dev_bits_half(float v) {
    // Minimal exact encoder for 1.0f (0x3c00) and 0.0f (0x0000)
    return (v == 1.0f) ? uint16_t(0x3c00u) : uint16_t(0x0000u);
}
static int g_zero_nz[128];
static inline bool zero_slot(const float* p) {
    const auto* words = reinterpret_cast<const uint32_t*>(p);
    int nz = 0;
    for (int i = int(threadIdx.x); i < int(kPackedHeadFloats); i += 128) nz |= (words[i] != 0u);
    g_zero_nz[threadIdx.x] = nz;
    g_cta_bar->arrive_and_wait();
    int any_nz = 0;
    for (int i = 0; i < 128; ++i) any_nz |= g_zero_nz[i];
    g_cta_bar->arrive_and_wait();
    return any_nz == 0;
}

static inline float block_sum_128(float v, float* /*part*/) {
    g_red_buf[threadIdx.x] = v;
    g_cta_bar->arrive_and_wait();
    float s = 0.0f;
    for (int i = 0; i < 128; ++i) s += g_red_buf[i];
    g_cta_bar->arrive_and_wait();
    return s;
}

static inline void leap_gdn_gate_from(float* alpha_out, float* beta_out,
                                      const float* alpha_in, const float* beta_in,
                                      const float* dt, const float* a,
                                      int h, std::size_t dst_at, std::size_t src_at) {
    const float g = alpha_in[src_at] + dt[h];
    alpha_out[dst_at] = std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * a[h]);
    beta_out[dst_at] = dev_sigmoid(beta_in[src_at]);
}

// === BEGIN VERBATIM EXTRACTED REAL BODY FROM gdn_leap.hip ===
""" + bdef_host + r"""
// === END VERBATIM EXTRACTED REAL BODY ===

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}
static inline int ulp_diff(float a, float b) {
    uint32_t ia = f32_bits(a), ib = f32_bits(b);
    int64_t sa = (ia & 0x80000000u) ? (int64_t(0x80000000u) - int64_t(ia)) : int64_t(ia);
    int64_t sb = (ib & 0x80000000u) ? (int64_t(0x80000000u) - int64_t(ib)) : int64_t(ib);
    return int(std::llabs(sa - sb));
}

struct GdnCase {
    const char* tag;
    int g;
    int first;
    int cnt;
    bool has_snap;
    bool zero_act;
    bool init_skinny;
    bool pre_inited;
};

static bool run_gdn_case(const GdnCase& gc, std::mt19937& rng) {
    const int k_heads = 2;
    const int n_head = 3;
    const int conv_heads = 2 * k_heads + n_head; // 7: Q=[0,1], K=[2,3], V=[4,5,6]
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;
    const std::size_t qg_stride = conv_dim + d_inner;
    const int total_rows = gc.first + std::max(gc.cnt, 1) + 2;
    const float norm_eps = 1e-6f;
    const int rank = 7;

    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    std::vector<float> qkv_gate(std::size_t(total_rows) * qg_stride, 0.0f);
    std::vector<float> beta_alpha(std::size_t(total_rows) * std::size_t(2 * n_head), 0.0f);
    std::vector<float> dt(n_head, 0.1f), a(n_head, -0.25f);
    // 16B-aligned conv_w
    float* conv_w = static_cast<float*>(std::aligned_alloc(16, 4u * conv_dim * sizeof(float)));
    if (!conv_w) std::abort();

    for (std::size_t i = 0; i < 4u * conv_dim; ++i) conv_w[i] = dist(rng) * 0.5f;
    if (!gc.zero_act) {
        for (auto& v : qkv_gate) v = dist(rng);
    }
    for (auto& v : beta_alpha) v = dist(rng);
    for (int h = 0; h < n_head; ++h) { dt[h] = 0.05f * (h + 1); a[h] = -0.15f * (h + 1); }

    std::vector<float> past(3u * conv_dim, 0.0f);
    if (!gc.zero_act) {
        for (auto& v : past) v = dist(rng);
    }
    std::vector<float> past_ref = past;

    const float kCanary = -777.5f;
    std::vector<float> snap(3u * conv_dim, kCanary);
    std::vector<float> snap_ref(3u * conv_dim, kCanary);
    std::vector<float> qkv_tmp(std::size_t(total_rows) * conv_dim, kCanary);
    std::vector<float> alpha_tmp(std::size_t(total_rows) * std::size_t(n_head), kCanary);
    std::vector<float> beta_tmp(std::size_t(total_rows) * std::size_t(n_head), kCanary);

    std::vector<float> state_seq(std::size_t(n_head) * kPackedHeadFloats, 0.0f);
    if (gc.pre_inited && gc.g >= 2 * k_heads) {
        const int h = gc.g - 2 * k_heads;
        auto* ph = reinterpret_cast<PackedHead*>(state_seq.data() + std::size_t(h) * kPackedHeadFloats);
        ph->hdr = {kPackMagic, 99u, 11u};
        for (int i = 0; i < kHeadDim; ++i) ph->smooth[0][i] = 0x1234u;
    }

    std::barrier<> cta_bar(128);
    g_cta_bar = &cta_bar;

    std::vector<std::thread> ths;
    ths.reserve(128);
    for (unsigned tid = 0; tid < 128; ++tid) {
        ths.emplace_back([&, tid]() {
            blockIdx = Dim3{unsigned(gc.g), 0, 0};
            threadIdx = Dim3{tid, 0, 0};
            if (gc.init_skinny) {
                leap_q4_conv_norm_gates_seq_body<true>(
                    qkv_gate.data(), beta_alpha.data(), conv_w,
                    past.data(), gc.has_snap ? snap.data() : nullptr, state_seq.data(),
                    gc.first, gc.cnt, qkv_tmp.data(), alpha_tmp.data(), beta_tmp.data(),
                    dt.data(), a.data(), n_head, k_heads, norm_eps, rank);
            } else {
                leap_q4_conv_norm_gates_seq_body<false>(
                    qkv_gate.data(), beta_alpha.data(), conv_w,
                    past.data(), gc.has_snap ? snap.data() : nullptr, nullptr,
                    gc.first, gc.cnt, qkv_tmp.data(), alpha_tmp.data(), beta_tmp.data(),
                    dt.data(), a.data(), n_head, k_heads, norm_eps, 0);
            }
        });
    }
    for (auto& t : ths) t.join();

    // Independent exact reference calculation
    const float inv_sqrt_128 = 1.0f / std::sqrt(128.0f);
    for (int r = 0; r < gc.cnt; ++r) {
        const std::size_t row = std::size_t(gc.first + r);
        float acts[128];
        for (int tid = 0; tid < 128; ++tid) {
            const int c = gc.g * kHeadDim + tid;
            float* p = past_ref.data() + 3u * c;
            const float x = qkv_gate[row * qg_stride + c];
            const float y = p[0] * conv_w[4 * c + 0] + p[1] * conv_w[4 * c + 1] +
                            p[2] * conv_w[4 * c + 2] + x * conv_w[4 * c + 3];
            acts[tid] = y * dev_sigmoid(y);
            p[0] = p[1]; p[1] = p[2]; p[2] = x;
            if (r == 0 && gc.has_snap) {
                snap_ref[3 * c + 0] = p[0];
                snap_ref[3 * c + 1] = p[1];
                snap_ref[3 * c + 2] = p[2];
            }
        }
        if (gc.g < 2 * k_heads) {
            float sq = 0.0f;
            for (int tid = 0; tid < 128; ++tid) sq += acts[tid] * acts[tid];
            const float denom = std::sqrt(sq + norm_eps);
            for (int tid = 0; tid < 128; ++tid) {
                const int c = gc.g * kHeadDim + tid;
                float ref = acts[tid] / denom;
                if (gc.g < k_heads) ref *= inv_sqrt_128;
                const float got = qkv_tmp[row * conv_dim + c];
                if (!std::isfinite(got) || ulp_diff(got, ref) > 2) {
                    std::fprintf(stderr, "[%s] QK MISMATCH r=%d tid=%d got=%.8g ref=%.8g ulp=%d\n",
                                 gc.tag, r, tid, got, ref, ulp_diff(got, ref));
                    std::free(conv_w);
                    return false;
                }
            }
        } else {
            const int h = gc.g - 2 * k_heads;
            for (int tid = 0; tid < 128; ++tid) {
                const int c = gc.g * kHeadDim + tid;
                const float got = qkv_tmp[row * conv_dim + c];
                if (f32_bits(got) != f32_bits(acts[tid])) {
                    std::fprintf(stderr, "[%s] V MISMATCH r=%d tid=%d got=%.8g ref=%.8g\n",
                                 gc.tag, r, tid, got, acts[tid]);
                    std::free(conv_w);
                    return false;
                }
            }
            float ref_a = 0.0f, ref_b = 0.0f;
            leap_gdn_gate_from(&ref_a, &ref_b, beta_alpha.data() + n_head, beta_alpha.data(),
                               dt.data(), a.data(), h, 0, row * std::size_t(2 * n_head) + std::size_t(h));
            if (f32_bits(alpha_tmp[row * n_head + h]) != f32_bits(ref_a) ||
                f32_bits(beta_tmp[row * n_head + h]) != f32_bits(ref_b)) {
                std::fprintf(stderr, "[%s] GATE MISMATCH r=%d\n", gc.tag, r);
                std::free(conv_w);
                return false;
            }
        }
    }

    // Exact 0-ULP past & snap checks (also covers cnt == 0 no-write invariant!)
    for (int tid = 0; tid < 128; ++tid) {
        const int c = gc.g * kHeadDim + tid;
        for (int k = 0; k < 3; ++k) {
            if (f32_bits(past[3 * c + k]) != f32_bits(past_ref[3 * c + k])) {
                std::fprintf(stderr, "[%s] PAST MISMATCH tid=%d k=%d\n", gc.tag, tid, k);
                std::free(conv_w);
                return false;
            }
            if (f32_bits(snap[3 * c + k]) != f32_bits(snap_ref[3 * c + k])) {
                std::fprintf(stderr, "[%s] SNAP MISMATCH tid=%d k=%d\n", gc.tag, tid, k);
                std::free(conv_w);
                return false;
            }
        }
    }

    // InitSkinny verification (fresh init vs idempotent preservation)
    if (gc.init_skinny && gc.g >= 2 * k_heads) {
        const int h = gc.g - 2 * k_heads;
        const auto* ph = reinterpret_cast<const PackedHead*>(state_seq.data() + std::size_t(h) * kPackedHeadFloats);
        if (gc.pre_inited) {
            if (ph->hdr.flags != 99u || ph->hdr.rank != 11u || ph->smooth[0][0] != 0x1234u) {
                std::fprintf(stderr, "[%s] InitSkinny overwrote already-initialized PackedHead!\n", gc.tag);
                std::free(conv_w);
                return false;
            }
        } else {
            if (ph->hdr.magic != kPackMagic || ph->hdr.rank != unsigned(rank) ||
                ph->smooth[0][0] != 0x3c00u || ph->group_scale[127][3] != 0x3c00u) {
                std::fprintf(stderr, "[%s] InitSkinny failed to initialize PackedHead!\n", gc.tag);
                std::free(conv_w);
                return false;
            }
        }
    }

    std::free(conv_w);
    std::printf("PASS %s\n", gc.tag);
    return true;
}

int main() {
    std::mt19937 rng(20261216u);
    const GdnCase cases[] = {
        {"Q_cnt1_snap_first2",        0, 2, 1, true,  false, false, false},
        {"Q_cnt3_nosnap_zero_act",    1, 0, 3, false, true,  false, false},
        {"K_cnt2_snap_no_inv128",     2, 1, 2, true,  false, false, false},
        {"V_cnt3_snap_gates",         4, 1, 3, true,  false, false, false},
        {"Q_cnt0_degenerate",         0, 0, 0, true,  false, false, false},
        {"V_init_skinny_fresh",       5, 0, 1, false, false, true,  false},
        {"V_init_skinny_idempotent",  6, 0, 1, false, false, true,  true},
    };
    for (const auto& c : cases) {
        if (!run_gdn_case(c, rng)) return 1;
    }
    return 0;
}
"""
    rc, out, err = _compile_and_run_cpp(harness, prefix="r11d_live_gdn_", use_sanitizers=True)
    if rc != 0:
        return False, f"rc={rc}\nstdout:\n{out}\nstderr:\n{err}"
    return True, out


def route_dispatch_model(
    mode: str,
    rows: int,
    n_in: int,
    n_pad: int,
    x_u32_aligned_16b: bool,
    env_256cta: bool,
    env_r16: bool,
) -> str:
    """Contract-derived routing table for imma_u4_dense_decode_prequant."""
    if rows < 1 or rows > 32 or (n_in & 127) != 0 or (n_pad & 63) != 0:
        return "reject"
    if env_256cta and 1 <= rows <= 8 and 1024 <= n_pad <= 4096 and (n_in & 1023) == 0:
        return "256cta_rN"
    if mode in ("HIP_CXX_HOST", "HIP_DEVICE"):
        if (
            env_256cta
            and env_r16
            and 9 <= rows <= 16
            and 1024 <= n_pad <= 4096
            and (n_in & 511) == 0
            and x_u32_aligned_16b
        ):
            return "256cta_r16"
        return "fw_rocm"
    return "musa_direct"


# ---------------------------------------------------------------------------
# Live gfx1030 ISA Compilation & Parsing (R4)
# ---------------------------------------------------------------------------
def compile_gfx1030_isa(
    src_path: Path,
    extra_includes: Sequence[Path],
    target_regexes: Sequence[str],
) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found (/opt/rocm/bin/hipcc missing)"
        hipcc = Path(found)

    inc_flags = [f"-I{p}" for p in extra_includes]
    with tempfile.TemporaryDirectory(prefix="r11c_isa_") as td:
        asm_path = Path(td) / f"{src_path.stem}.s"
        cmd = [
            str(hipcc),
            "-O3",
            "-std=c++20",
            "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            "-S",
            "--cuda-device-only",
            *inc_flags,
            str(src_path),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            return {}, res.stderr[-3000:]
        asm_text = asm_path.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    yaml_m = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", asm_text, re.S)
    if yaml_m:
        for blk in re.split(r"(?=- \.agpr_count:|- \.args:)", yaml_m.group(1)):
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue

            def _gi(key: str) -> int:
                mm = re.search(rf"\.{key}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1

            meta[nm.group(1)] = {
                "vgpr": _gi("vgpr_count"),
                "sgpr": _gi("sgpr_count"),
                "spill": _gi("vgpr_spill_count"),
                "priv": _gi("private_segment_fixed_size"),
                "lds": _gi("group_segment_fixed_size"),
            }

    compiled_pats = [re.compile(p) for p in target_regexes]
    out: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm_text, flags=re.M):
        m = re.match(r"\s*\.globl\s+(\S+)", sec)
        if not m:
            continue
        sym = m.group(1)
        if not any(p.search(sym) for p in compiled_pats):
            continue
        body = sec.split(".Lfunc_end")[0]
        lines = body.splitlines()
        first_gload_x4_line = -1
        first_inner_loop_line = -1
        for idx, ln in enumerate(lines, 1):
            if first_gload_x4_line < 0 and "global_load_dwordx4" in ln:
                first_gload_x4_line = idx
            if first_inner_loop_line < 0 and "This Inner Loop Header" in ln:
                first_inner_loop_line = idx
        md = meta.get(sym, {"vgpr": -1, "sgpr": -1, "spill": -1, "priv": -1, "lds": -1})
        out[sym] = KernelIsaStats(
            name=sym,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill=md["spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)_\w+", body)),
            flat_load_x4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            global_load_x4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            first_gload_x4_line=first_gload_x4_line,
            first_inner_loop_line=first_inner_loop_line,
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            v_dot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
            v_sqrt_f32=len(re.findall(r"\bv_sqrt_f32\w*", body)),
            v_rsq_f32=len(re.findall(r"\bv_rsq_f32\w*", body)),
            v_div_fmas_f32=len(re.findall(r"\bv_div_fmas_f32\w*", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
        )
    return out, None


# ---------------------------------------------------------------------------
# Clean Contract-Compliant Fixtures for R5 Adversarial Mutant Kill Matrix
# ---------------------------------------------------------------------------
CLEAN_U4_FIXTURE = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool imma_rocm_dense_256cta_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_DENSE_256CTA_R16");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_DENSE_256CTA_R16='%s'\n", v);
        std::abort();
    }();
    return on;
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r16_kernel(const uint4* __restrict__ w_u4,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const uint32_t* __restrict__ x_u32,
                                       const float* __restrict__ x_scales,
                                       const uint32_t* __restrict__ x_sums,
                                       float* __restrict__ y,
                                       int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 >> 7;
    const int r_base = k_sub * 2;
    alignas(16) __shared__ uint32_t sx[16 * 128];
    auto load_chunk = [&](int p) {
        const int ri0 = k_sub;
        const int ri1 = k_sub + 8;
        const int w4 = lane32;
        const size_t p_off = size_t(p) * 128u;
        uint4 v0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri0 < rows) v0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * size_t(k_u32) + p_off)[w4];
        uint4 v1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri1 < rows) v1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * size_t(k_u32) + p_off)[w4];
        reinterpret_cast<uint4*>(sx + ri0 * 128)[w4] = v0;
        reinterpret_cast<uint4*>(sx + ri1 * 128)[w4] = v1;
    };
    load_chunk(0);
    __syncthreads();
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 wv = wp[0];
    for (int p = 0; p < n_passes; ++p) {
        for (int kt = 0; kt < 4; ++kt) {
            const int g_kt_nxt = p * 4 + kt + 1;
            const uint4 wv_nxt = (g_kt_nxt < k128) ? wp[size_t(g_kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp0 = sx + r_base * 128 + kt * 32 + k4;
            const uint32_t* xp1 = xp0 + 128;
            (void)xp1;
            wv = wv_nxt;
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b8 * 8 + (lane32 >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu7 = w_sums[mr] << 7;
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
            if (r_base < rows) {
                y[size_t(r_base) * ldo + size_t(mr)] =
                    float(int32_t(acc0 - wsu7 - (x_sums[r_base] << 3) + bias)) * (ws * x_scales[r_base]);
            }
            if (r_base + 1 < rows) {
                y[size_t(r_base + 1) * ldo + size_t(mr)] =
                    float(int32_t(acc1 - wsu7 - (x_sums[r_base + 1] << 3) + bias)) * (ws * x_scales[r_base + 1]);
            }
        }
    }
}
#endif

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    static const bool dense_256cta_on = true;
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 && ((w.n_in & 1023) == 0)) {
        imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>();
        return true;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (dense_256cta_on && imma_rocm_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_r16_kernel<<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                          y, w.n_in, w.n_out, n_pad, cx.rows, out_scale, st);
#endif
    return true;
}
"""

CLEAN_GDN_FIXTURE = r"""
template <bool InitSkinny>
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past_seq,
    float* __restrict__ snap_seq,
    float* __restrict__ state_seq,
    int first,
    int cnt,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps,
    int rank) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;
    const std::size_t qg_stride = conv_dim + d_inner;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w4.x + s1 * w4.y + s2 * w4.z + x * w4.w;
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }
        if (g < 2 * k_heads) {
            const float sq = block_sum_128(act * act, part);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__MUSA_BUILD__)
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            float out_v = act * rsqrtf(sq + norm_eps);
            if (g < k_heads) out_v *= kInvSqrtHeadDim;
            qkv_tmp[row * conv_dim + c] = out_v;
#else
            float out_v = act / sqrtf(sq + norm_eps);
            if (g < k_heads) out_v *= (1.0f / sqrtf(float(kHeadDim)));
            qkv_tmp[row * conv_dim + c] = out_v;
#endif
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0; p[1] = s1; p[2] = s2;
    if constexpr (InitSkinny) {
        (void)state_seq; (void)rank;
    }
}
"""


# ---------------------------------------------------------------------------
# Unittest Suite (Table-Driven CCT over 2^5 Meaningful Subsets)
# ---------------------------------------------------------------------------
class TestWaveR11cWoR16AndGdnConvAdversarial(unittest.TestCase):
    _u4_isa_cache: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None
    _gdn_isa_cache: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_u4 = SRC_U4_EXP.read_text(encoding="utf-8")
        cls.src_gdn = SRC_GDN.read_text(encoding="utf-8")

    # Subset {R1}: 256cta_r16 kernel contract, dispatch gates, MUSA isolation & live fail-closed env probe
    def test_01_r1_wo_256cta_r16_contract_and_env_failclosed(self) -> None:
        findings = audit_r1_wo_256cta_r16(self.src_u4)
        self.assertEqual(
            findings,
            [],
            "R1 violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )
        hip_host, pp_errs = preprocess_mode(strip_comments(self.src_u4), MODES["HIP_CXX_HOST"])
        self.assertEqual(pp_errs, [])
        env_info = extract_env_helper_for(hip_host, ENV_WO_R16)
        self.assertIsNotNone(env_info, f"Missing live env helper for {ENV_WO_R16}")
        fn_name, fn_code = env_info
        env_table: List[Tuple[Dict[str, Optional[str]], Optional[int], bool]] = [
            ({ENV_WO_R16: None}, 1, False),
            ({ENV_WO_R16: ""}, 1, False),
            ({ENV_WO_R16: "1"}, 1, False),
            ({ENV_WO_R16: "0"}, 0, False),
            ({ENV_WO_R16: "2"}, None, True),
            ({ENV_WO_R16: "-1"}, None, True),
            ({ENV_WO_R16: "abc"}, None, True),
            ({ENV_WO_R16: "01"}, None, True),
            ({ENV_WO_R16: "1 "}, None, True),
        ]
        probe_errs = run_live_env_matrix_probe(fn_name, fn_code, env_table)
        self.assertEqual(probe_errs, [], "Live env probe failures:\n" + "\n".join(probe_errs))

    # Subset {R2}: gdn_leap conv_norm_gates float4 hoist + merged rsqrtf + kInvSqrtHeadDim exactness
    def test_02_r2_gdn_conv_vec4_hoist_and_rsqrt(self) -> None:
        findings = audit_r2_gdn_conv_vec4_rsqrt(self.src_gdn)
        self.assertEqual(
            findings,
            [],
            "R2 violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R1, R2, R3}: Algorithm G CCT dispatch table + LIVE C++20 256T/128T ASan execution of real kernels
    def test_03_r3_live_kernel_execution_and_cct_matrix(self) -> None:
        # Part A: Constrained Combinatorial Dispatch Table (16 distinct boundary/interaction witnesses)
        dispatch_table = (
            # (tag, mode, rows, n_in, n_pad, aligned16, env_256cta, env_r16, expected)
            ("hip_r8_stays_rN",           "HIP_CXX_HOST",  8, 2048, 2048, True,  True,  True,  "256cta_rN"),
            ("hip_r9_odd_hits_r16",       "HIP_CXX_HOST",  9, 2048, 2048, True,  True,  True,  "256cta_r16"),
            ("hip_r9_k512_1pass_r16",     "HIP_CXX_HOST",  9,  512, 1024, True,  True,  True,  "256cta_r16"),
            ("hip_r12_k1024_hits_r16",    "HIP_CXX_HOST", 12, 1024, 1024, True,  True,  True,  "256cta_r16"),
            ("hip_r16_k4096_n4096_r16",   "HIP_CXX_HOST", 16, 4096, 4096, True,  True,  True,  "256cta_r16"),
            ("hip_misaligned_xu32_fw",    "HIP_CXX_HOST", 16, 2048, 2048, False, True,  True,  "fw_rocm"),
            ("hip_r17_fallback_fw",       "HIP_CXX_HOST", 17, 2048, 2048, True,  True,  True,  "fw_rocm"),
            ("hip_npad512_fallback_fw",   "HIP_CXX_HOST", 16, 2048,  512, True,  True,  True,  "fw_rocm"),
            ("hip_npad6144_fallback_fw",  "HIP_CXX_HOST", 16, 2048, 6144, True,  True,  True,  "fw_rocm"),
            ("hip_k768_fallback_fw",      "HIP_CXX_HOST", 16,  768, 2048, True,  True,  True,  "fw_rocm"),
            ("hip_r16_off_fallback_fw",   "HIP_CXX_HOST", 16, 2048, 2048, True,  True,  False, "fw_rocm"),
            ("hip_256cta_off_precedence", "HIP_CXX_HOST", 16, 2048, 2048, True,  False, True,  "fw_rocm"),
            ("musa_r8_hits_rN",           "MUSA_DEVICE",   8, 2048, 2048, True,  True,  True,  "256cta_rN"),
            ("musa_r16_isolated",         "MUSA_DEVICE",  16, 2048, 2048, True,  True,  True,  "musa_direct"),
            ("hip_r0_reject",             "HIP_CXX_HOST",  0, 2048, 2048, True,  True,  True,  "reject"),
            ("hip_r33_reject",            "HIP_CXX_HOST", 33, 2048, 2048, True,  True,  True,  "reject"),
        )
        for tag, mode, rows, n_in, n_pad, aligned16, e256, er16, exp in dispatch_table:
            with self.subTest(dispatch=tag):
                self.assertEqual(route_dispatch_model(mode, rows, n_in, n_pad, aligned16, e256, er16), exp)

        # Part B: LIVE 256-thread ASan+UBSan execution of REAL imma_u4_c64_prequant_256cta_r16_kernel
        hip_dev_u4, u4_pp_errs = preprocess_mode(strip_comments(self.src_u4), MODES["HIP_DEVICE"])
        self.assertEqual(u4_pp_errs, [])
        ok_u4, msg_u4 = run_live_wo_r16_kernel_tests(hip_dev_u4)
        self.assertTrue(ok_u4, f"Live 256T execution of {K_WO_R16} failed:\n{msg_u4}")

        # Part C: LIVE 128-thread ASan+UBSan execution of REAL leap_q4_conv_norm_gates_seq_body
        k_inv_bits = struct.unpack("<I", struct.pack("<f", 0.08838834764831845))[0]
        self.assertEqual(k_inv_bits, 0x3DB504F3)
        hip_dev_gdn, gdn_pp_errs = preprocess_mode(strip_comments(self.src_gdn), MODES["HIP_DEVICE"])
        self.assertEqual(gdn_pp_errs, [])
        ok_gdn, msg_gdn = run_live_gdn_conv_kernel_tests(hip_dev_gdn)
        self.assertTrue(ok_gdn, f"Live 128T execution of {FN_CONV_BODY} failed:\n{msg_gdn}")

    # Subset {R1, R4}: Live gfx1030 ISA gate for Wave R11-C imma_u4_c64_prequant_256cta_r16_kernel
    def test_04a_r4_live_gfx1030_isa_wo_r16(self) -> None:
        u4_incs = (
            GM_SRC,
            REPO_ROOT / "core" / "include",
            UP_ENG / "include",
            HIP_COMPAT,
            UP_ENG / "src" / "poly",
            UP_ENG / "src" / "kernels" / "cuda",
            REPO_ROOT / "features" / "batch-copy-draft" / "src",
        )
        if self.__class__._u4_isa_cache is None:
            self.__class__._u4_isa_cache = compile_gfx1030_isa(SRC_U4_EXP, u4_incs, (K_WO_R16,))
        u4_stats, u4_err = self.__class__._u4_isa_cache
        self.assertIsNone(u4_err, f"Live gfx1030 compile failed for imma_u4_experts.hip:\n{u4_err}")

        wo_syms = [s for nm, s in u4_stats.items() if K_WO_R16 in nm]
        self.assertTrue(wo_syms, f"No {K_WO_R16} symbol emitted in gfx1030 ISA")
        u4_fails: List[str] = []
        for st in wo_syms:
            if st.vgpr < 0 or st.vgpr > 52:
                u4_fails.append(f"{st.name}: vgpr={st.vgpr} > 52")
            if st.spill != 0:
                u4_fails.append(f"{st.name}: spill={st.spill} != 0")
            if st.priv != 0:
                u4_fails.append(f"{st.name}: priv={st.priv} != 0")
            if st.lds > 8192:
                u4_fails.append(f"{st.name}: lds={st.lds} > 8192")
            if st.flat_all != 0:
                u4_fails.append(f"{st.name}: flat_all={st.flat_all} != 0 (flat_load_x4={st.flat_load_x4})")
            if st.global_load_x4 < 1:
                u4_fails.append(f"{st.name}: global_load_dwordx4={st.global_load_x4} < 1")
            if st.ds_swizzle < 4:
                u4_fails.append(f"{st.name}: ds_swizzle_b32={st.ds_swizzle} < 4")
            if st.v_dot4 < 1:
                u4_fails.append(f"{st.name}: v_dot4_u32_u8={st.v_dot4} < 1")
            if st.s_barrier > 4:
                u4_fails.append(f"{st.name}: s_barrier={st.s_barrier} > 4")
        self.assertEqual(u4_fails, [], "Wave R11-C ISA gate failures:\n" + "\n".join(u4_fails))

    # Subset {R2, R4}: Live gfx1030 ISA gates for ALL 4 Wave R11-D gdn_leap conv_norm_gates kernels
    def test_04b_r4_live_gfx1030_isa_gdn_conv(self) -> None:
        gdn_incs = (
            LQ_INC,
            LQ_SRC,
            GM_SRC,
            REPO_ROOT / "core" / "include",
            UP_ENG / "include",
            HIP_COMPAT,
            UP_ENG / "src" / "poly",
            UP_ENG / "src" / "kernels" / "cuda",
        )
        if self.__class__._gdn_isa_cache is None:
            self.__class__._gdn_isa_cache = compile_gfx1030_isa(
                SRC_GDN,
                gdn_incs,
                (
                    r"leap_q4_conv_norm_gates_seqs8_kernel",
                    r"leap_q4_conv_norm_gates_seqs4_kernel",
                    r"leap_q4_conv_norm_gates_seqs_kernel",
                ),
            )
        gdn_stats, gdn_err = self.__class__._gdn_isa_cache
        self.assertIsNone(gdn_err, f"Live gfx1030 compile failed for gdn_leap.hip:\n{gdn_err}")

        groups = (
            ("CONV_SEQS8", [s for nm, s in gdn_stats.items() if "conv_norm_gates_seqs8_kernel" in nm], 4, 64),
            ("CONV_SEQS4", [s for nm, s in gdn_stats.items() if "conv_norm_gates_seqs4_kernel" in nm], 4, 64),
            ("CONV_SEQS_F", [s for nm, s in gdn_stats.items() if "conv_norm_gates_seqs_kernelILb0" in nm], 4, 64),
            ("CONV_SEQS_T", [s for nm, s in gdn_stats.items() if "conv_norm_gates_seqs_kernelILb1" in nm], 8, 512),
        )
        gdn_fails: List[str] = []
        for label, group, max_bar, max_lds in groups:
            self.assertTrue(group, f"{label} symbol not emitted in gfx1030 ISA")
            for st in group:
                if st.vgpr < 0 or st.vgpr > 32:
                    gdn_fails.append(f"[{label}] vgpr={st.vgpr} > 32")
                if st.spill != 0:
                    gdn_fails.append(f"[{label}] spill={st.spill} != 0")
                if st.priv != 0:
                    gdn_fails.append(f"[{label}] priv={st.priv} != 0")
                if st.lds > max_lds:
                    gdn_fails.append(f"[{label}] lds={st.lds} > {max_lds}")
                if st.flat_all != 0:
                    gdn_fails.append(f"[{label}] flat={st.flat_all} != 0")
                if st.global_load_x4 < 1:
                    gdn_fails.append(f"[{label}] global_load_dwordx4={st.global_load_x4} < 1")
                if st.first_inner_loop_line > 0 and (
                    st.first_gload_x4_line < 0 or st.first_gload_x4_line >= st.first_inner_loop_line
                ):
                    gdn_fails.append(
                        f"[{label}] global_load_dwordx4 (L{st.first_gload_x4_line}) NOT hoisted before "
                        f"inner loop header (L{st.first_inner_loop_line})"
                    )
                if st.v_sqrt_f32 != 0:
                    gdn_fails.append(f"[{label}] v_sqrt_f32={st.v_sqrt_f32} != 0 (sqrtf+fdiv not eliminated)")
                if st.v_rsq_f32 < 1:
                    gdn_fails.append(f"[{label}] v_rsq_f32={st.v_rsq_f32} < 1 (hardware rsqrtf missing)")
                if st.v_div_fmas_f32 > 4:
                    gdn_fails.append(f"[{label}] v_div_fmas_f32={st.v_div_fmas_f32} > 4 (L2 norm fdiv still emitted)")
                if st.s_barrier > max_bar:
                    gdn_fails.append(
                        f"[{label}] s_barrier={st.s_barrier} > {max_bar} (Q/K block_sum_128 not merged)"
                    )
        self.assertEqual(gdn_fails, [], "Wave R11-D ISA gate failures:\n" + "\n".join(gdn_fails))

    # Subset {R5}: Adversarial 14-Mutant Kill Matrix (proving 0 false positives & 14/14 kills)
    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        self.assertEqual(audit_r1_wo_256cta_r16(CLEAN_U4_FIXTURE), [], "Clean U4 fixture false positive!")
        self.assertEqual(audit_r2_gdn_conv_vec4_rsqrt(CLEAN_GDN_FIXTURE), [], "Clean GDN fixture false positive!")

        def _mut_u4(old: str, new: str) -> str:
            self.assertIn(old, CLEAN_U4_FIXTURE, f"Mutant anchor missing in U4 fixture: {old!r}")
            return CLEAN_U4_FIXTURE.replace(old, new, 1)

        def _mut_gdn(old: str, new: str) -> str:
            self.assertIn(old, CLEAN_GDN_FIXTURE, f"Mutant anchor missing in GDN fixture: {old!r}")
            return CLEAN_GDN_FIXTURE.replace(old, new, 1)

        mutant_table = (
            ("M01_DROP_R16_ENV_ABORT", "u4", _mut_u4("std::abort();", "return true;"), "R1_ENV_NOT_FAILCLOSED"),
            ("M02_ALLOW_ROWS_17_IN_R16", "u4", _mut_u4("cx.rows <= 16", "cx.rows <= 32"), "R1_GATE_ROWS_HI"),
            (
                "M03_ALLOW_NPAD_6144_IN_R16",
                "u4",
                _mut_u4(
                    "cx.rows <= 16 && n_pad >= 1024 && n_pad <= 4096",
                    "cx.rows <= 16 && n_pad >= 1024 && n_pad <= 8192",
                ),
                "R1_GATE_NPAD_HI",
            ),
            ("M04_DROP_R16_ROW1_GUARD", "u4", _mut_u4("if (r_base + 1 < rows) {", "if (true) {"), "R1_EPILOGUE_R1_GUARD"),
            ("M05_CORRUPT_BIAS_SHIFT", "u4", _mut_u4("uint32_t(n_in) << 10", "2048u << 10"), "R1_EPILOGUE_BIAS_EXACT"),
            (
                "M06_OOB_PREFETCH_NO_GUARD",
                "u4",
                _mut_u4(
                    "(g_kt_nxt < k128) ? wp[size_t(g_kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u)",
                    "wp[size_t(g_kt_nxt) * 256u]",
                ),
                "R1_PREFETCH_OOB_GUARD",
            ),
            ("M07_HARDCODE_4_PASSES", "u4", _mut_u4("const int n_passes = k_u32 >> 7;", "constexpr int n_passes = 4;"), "R1_N_PASSES_GENERALIZED"),
            (
                "M08_DROP_OOB_ROW_NEUTRAL_FILL",
                "u4",
                _mut_u4(
                    "uint4 v0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);\n        if (ri0 < rows) v0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * size_t(k_u32) + p_off)[w4];\n        uint4 v1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);\n        if (ri1 < rows) v1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * size_t(k_u32) + p_off)[w4];",
                    "uint4 v0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * size_t(k_u32) + p_off)[w4];\n        uint4 v1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * size_t(k_u32) + p_off)[w4];",
                ),
                "R1_OOB_ROW_NEUTRAL_FILL",
            ),
            (
                "M09_REVERT_CONVW_SCALAR",
                "gdn",
                _mut_gdn(
                    "const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];",
                    "const float* w = conv_w + std::size_t(4) * c;",
                ).replace(
                    "s0 * w4.x + s1 * w4.y + s2 * w4.z + x * w4.w",
                    "s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3]",
                ),
                "R2_CONVW_FLOAT4_MISSING",
            ),
            (
                "M10_CONVW_FLOAT4_INSIDE_LOOP",
                "gdn",
                _mut_gdn("const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];", "").replace(
                    "const float x = qkv_gate[row * qg_stride + c];",
                    "const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];\n        const float x = qkv_gate[row * qg_stride + c];",
                ),
                "R2_CONVW_HOIST_OUTSIDE_LOOP",
            ),
            (
                "M11_REVERT_ACT_DIV_SQRTF",
                "gdn",
                _mut_gdn("float out_v = act * rsqrtf(sq + norm_eps);", "float out_v = act / sqrtf(sq + norm_eps);"),
                "R2_SCALAR_DIV_SQRTF_PRESENT",
            ),
            ("M12_WRONG_INV_SQRT_CONST", "gdn", _mut_gdn("0.08838834764831845f", "0.088388f"), "R2_INV_SQRT_CONST_INEXACT"),
            (
                "M13_DROP_XU32_16B_ALIGN_GUARD",
                "u4",
                _mut_u4(" && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)", ""),
                "R1_GATE_XU32_ALIGN16",
            ),
            (
                "M14_UNMERGED_QK_DUPLICATE_BLOCK_SUM",
                "gdn",
                _mut_gdn(
                    "if (g < 2 * k_heads) {\n            const float sq = block_sum_128(act * act, part);",
                    "if (g < k_heads) {\n            const float sq = block_sum_128(act * act, part);\n            qkv_tmp[row * conv_dim + c] = act * rsqrtf(sq + norm_eps) * 0.08838834764831845f;\n        } else if (g < 2 * k_heads) {\n            const float sq = block_sum_128(act * act, part);",
                ),
                "R2_DUPLICATE_BLOCK_SUM",
            ),
        )

        for mname, kind, mutated_src, expected_rule in mutant_table:
            with self.subTest(mutant=mname):
                res = (
                    audit_r1_wo_256cta_r16(mutated_src)
                    if kind == "u4"
                    else audit_r2_gdn_conv_vec4_rsqrt(mutated_src)
                )
                rules = {f.rule for f in res}
                self.assertIn(
                    expected_rule,
                    rules,
                    f"Mutant {mname} survived! Expected rule `{expected_rule}`, got {sorted(rules)}",
                )


if __name__ == "__main__":
    unittest.main()
