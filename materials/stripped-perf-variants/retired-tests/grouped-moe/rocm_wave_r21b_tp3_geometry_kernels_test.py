#!/usr/bin/env python3
"""
Wave R21-B (TP3 Geometry Kernel Unlocks) — Independent Adversarial QA Suite
===========================================================================

Ordered Requirements (N = 5):
  R1_QSA_NON8_GQA_AND_128T_OOB_FREE:
      - qwen4_hip.cpp::q4_prep_fp16_heads_ok accepts {(16,2),(8,1),(6,1),(4,2)} and rejects
        all invalid pairs {(5,2),(10,1),(0,1),(9,1),(16,0),(6,2),(4,1),(12,2),(8,2),(-6,1)}.
      - qsa_fp16_musa.hip dispatches all 4 prep kernel families (musa, window, host4, host16)
        for <16,2>, <8,1>, <6,1>, <4,2> and rejects invalid head geometries.
      - attend_fp16_{dense,selected,seqs}_musa accept (heads % kv_heads == 0 && 1 <= gqa <= 8)
        and reject invalid ratios (9:1, 5:2, 0:1, 8:0, 16:1).
      - ov_fp16_scan_core (HIP & MUSA) and ov_fp16_qhead_direct1_core generalize kh*gqa+hh and
        head_idx/gqa with strict hh<gqa guards WITHOUT placing __syncthreads() inside divergent
        hh<gqa branches; verified live under 128-thread C++20 ASan+UBSan with tight-heap allocations.
  R2_ROUTER_MOD3_PARITY_AND_WAVE32_SIM:
      - imma_repack.hip defines imma_expert_owned_by_rank(eid, parity_rank) with full backward
        compatibility: parity_rank < 0 -> all 256; 0..15 -> (eid & 1) == parity_rank (128+128);
        >= 16 -> world = parity_rank >> 4, rem = parity_rank & 15, (eid % world) == rem
        (TP3 48/49/50 -> 86+85+85 disjoint partition of [0..255]).
      - Zero hardcoded `(out_id & 1) != parity_rank` / `(eid & 1) != parity_rank` leaks remain
        in imma_repack.hip; live 32-lane wave simulation verifies softmax-before-filter 0-ULP sum
        invariance across TP3 ranks {48, 49, 50}.
  R3_PERHEAD128_NIN_RELAX_AND_GDN_SINGLE_SEQ_PH128:
      - imma_u4_experts.hip::imma_u4_dense_decode_perhead128 accepts HIP n_in in
        {1024, 1280, 1536, 1792, 2048} (rows 1..16 -> fw_perhead128) and 4096 (rows 1..8 -> 256cta),
        while rejecting invalid n_in in {0, 256, 512, 768, 1152, 2304, 4352} (specifically catching
        2304 which would silently truncate in 256cta's 1024-stride loop!) and preserving MUSA bounds.
      - Live 128T ASan+UBSan execution of imma_u4_c64_fw_perhead128_rN_kernel<128, {4,8}, 512> on
        n_in in {1024, 1280, 1536} with non-32-aligned n_out and h_bias 4x trap proves 0-ULP parity.
      - leapquant-v3/src/seams_qwen4.cpp unlocks single-sequence GDN use_ph128 under STRATA_USE_HIP
        gated by herd_imma_can_perhead128_wo AND arms arm_ph128 under STRATA_USE_HIP, with zero
        MUSA-only symbol leaks and closed helper definitions.
  R4_LIVE_GFX1030_ISA_HARD_GATES:
      - Real hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only on qsa_fp16_musa.hip,
        imma_repack.hip, and imma_u4_experts.hip verifies <6,1>/<4,2> instantiations and hard ISA
        gates (VGPR <= 64, spill == 0, priv == 0, flat == 0, LDS invariant).
  R5_GOLDEN_ZERO_FP_AND_12_MUTANT_KILL_MATRIX:
      - Self-contained canonical golden bundle passes all static + live C++20 128T ASan+UBSan checks
        with 0 false positives, and 12 single-fault adversarial mutants are killed 12/12.

Algorithm G Coordinates (CCT Axes):
  tp_rank in {0:(6,1), 1:(4,2), 2:(6,1)} x tp2_reg in {(8,1),(16,2)} x
  build_mode in {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST} x
  n_in in {512, 768, 1024, 1152, 1280, 1536, 2048, 2304, 4096, 4352} x
  parity_rank in {-1, 0, 1, 48, 49, 50, 64, 65, 66, 67} x
  qsa_mode in {scan_split, scan_direct, scan_direct_ph128, scan_selected, direct1, direct1_ph128}
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_QSA_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"
SRC_QWEN4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qwen4_hip.cpp"
SRC_REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
SRC_U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SRC_SEAMS_Q4 = REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"

HIP_COMPAT_DIR = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
UPSTREAM_INC_DIR = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
GROUPED_MOE_SRC_DIR = REPO_ROOT / "features" / "grouped-moe" / "src"
TQ_INC_DIR = REPO_ROOT / "features" / "turboquant-kv" / "include"
KV_RT_INC_DIR = REPO_ROOT / "features" / "kv-runtime" / "include"


@dataclasses.dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclasses.dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill_v: int
    spill_s: int
    priv: int
    lds: int
    flat_all: int
    s_barrier: int


# ---------------------------------------------------------------------------
# Comment stripping, 4-mode preprocessor evaluator & balanced extraction helpers
# ---------------------------------------------------------------------------

def strip_comments_preserve_lines(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "__clang__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, mode_name: str) -> Tuple[str, List[str]]:
    macros = dict(MODES[mode_name])
    clean = strip_comments_preserve_lines(src)
    # Join backslash-continued preprocessor lines conservatively
    lines = clean.splitlines()
    out: List[str] = []
    errors: List[str] = []
    # Stack entries: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []

    def is_active() -> bool:
        return stack[-1][2] if stack else True

    i = 0
    while i < len(lines):
        raw_ln = lines[i]
        ln = raw_ln
        while ln.rstrip().endswith("\\") and i + 1 < len(lines):
            ln = ln.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
        s = ln.lstrip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw == "ifdef":
                    parent = is_active()
                    cond = bool(re.match(r"^[A-Za-z_]\w*", rest) and re.match(r"^[A-Za-z_]\w*", rest).group(0) in macros)
                    cur = parent and cond
                    stack.append((parent, cond, cur))
                    out.append("")
                elif kw == "ifndef":
                    parent = is_active()
                    cond = bool(re.match(r"^[A-Za-z_]\w*", rest) and re.match(r"^[A-Za-z_]\w*", rest).group(0) not in macros)
                    cur = parent and cond
                    stack.append((parent, cond, cur))
                    out.append("")
                elif kw == "if":
                    parent = is_active()
                    cond = _eval_pp_expr(rest, macros) if parent else False
                    stack.append((parent, cond, parent and cond))
                    out.append("")
                elif kw == "elif":
                    if not stack:
                        errors.append(f"{mode_name}: stray #elif at line {i + 1}")
                    else:
                        parent, taken, _ = stack.pop()
                        cond = (not taken) and (_eval_pp_expr(rest, macros) if parent else False)
                        stack.append((parent, taken or cond, parent and cond))
                    out.append("")
                elif kw == "else":
                    if not stack:
                        errors.append(f"{mode_name}: stray #else at line {i + 1}")
                    else:
                        parent, taken, _ = stack.pop()
                        cur = parent and (not taken)
                        stack.append((parent, True, cur))
                    out.append("")
                elif kw == "endif":
                    if not stack:
                        errors.append(f"{mode_name}: stray #endif at line {i + 1}")
                    else:
                        stack.pop()
                    out.append("")
                elif kw == "define":
                    if is_active():
                        md = re.match(r"^([A-Za-z_]\w*)(?:\s+(\d+))?", rest)
                        if md and not re.match(r"^[A-Za-z_]\w*\(", rest):
                            macros[md.group(1)] = int(md.group(2)) if md.group(2) else 1
                    out.append(ln if is_active() else "")
                elif kw == "undef":
                    if is_active():
                        mu = re.match(r"^([A-Za-z_]\w*)", rest)
                        if mu:
                            macros.pop(mu.group(1), None)
                    out.append("")
                i += 1
                continue
        out.append(ln if is_active() else "")
        i += 1
    if stack:
        errors.append(f"{mode_name}: {len(stack)} unclosed #if block(s)")
    return "\n".join(out), errors


def find_balanced(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_pos
    n = len(text)
    while i < n:
        ch = text[i]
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


def strip_balanced_macro_call(code: str, macro_name: str) -> str:
    """Strip e.g. `__launch_bounds__(THREADS, R == 16 ? 2 : 4)` cleanly even with nested parens."""
    out = code
    while True:
        idx = out.find(macro_name)
        if idx < 0:
            break
        p0 = out.find("(", idx + len(macro_name))
        if p0 < 0 or out[idx + len(macro_name):p0].strip() != "":
            break
        p1 = find_balanced(out, p0, "(", ")")
        if p1 < 0:
            break
        out = out[:idx] + out[p1 + 1:]
    return out


def extract_function_def(src: str, func_name: str) -> Optional[str]:
    """Linear-time O(N) function definition extractor including preceding template<...> header."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    pos = 0
    while True:
        m = pat.search(src, pos)
        if not m:
            return None
        name_start = m.start()
        lparen = src.find("(", name_start)
        rparen = find_balanced(src, lparen, "(", ")")
        if rparen < 0:
            return None
        # Inspect tail after ')' for optional qualifiers (const, noexcept, -> ret) before '{' or ';'
        k = rparen + 1
        n = len(src)
        brace = -1
        while k < n:
            ch = src[k]
            if ch == ";":
                break
            if ch == "{":
                brace = k
                break
            k += 1
        if brace < 0:
            pos = rparen + 1
            continue
        # Ensure this isn't a control statement or call inside an expression (check preceding non-ws char)
        prev_i = name_start - 1
        while prev_i >= 0 and src[prev_i] in " \t\r\n":
            prev_i -= 1
        if prev_i >= 0 and src[prev_i] in ".>(,=:+-*/&|!?":
            pos = rparen + 1
            continue
        end_brace = find_balanced(src, brace, "{", "}")
        if end_brace < 0:
            return None
        # Walk backwards line-by-line to collect return type, attributes, and template<...>
        line_start = src.rfind("\n", 0, name_start) + 1
        start = line_start
        # Scan up to 10 preceding lines for template/attributes/return-type continuation
        cur = line_start
        for _ in range(12):
            prev_nl = src.rfind("\n", 0, cur - 1) if cur > 0 else -1
            pline = src[prev_nl + 1:cur].strip()
            if not pline:
                cur = prev_nl + 1
                continue
            if (
                pline.startswith("template")
                or pline.startswith("__")
                or pline.startswith("inline")
                or pline.startswith("static")
                or pline.startswith("extern")
                or pline.startswith("void")
                or pline.startswith("bool")
                or pline.startswith("int")
                or pline.startswith("float")
                or pline.startswith("uint")
            ):
                start = prev_nl + 1
                cur = prev_nl + 1
                if pline.startswith("template"):
                    break
            else:
                break
        return src[start:end_brace + 1]


def extract_all_functions_mentioning(src: str, token: str) -> List[Tuple[str, str]]:
    """Return (func_name, body) for every top-level __global__/__device__ kernel mentioning token."""
    results: List[Tuple[str, str]] = []
    seen = set()
    for m in re.finditer(r"__global__\s+void\b", src):
        # Find function name after __global__ void [__launch_bounds__(...)]
        tail = src[m.end():m.end() + 400]
        tail_clean = strip_balanced_macro_call(tail, "__launch_bounds__")
        mn = re.search(r"\b([A-Za-z_]\w*)\s*\(", tail_clean)
        if not mn:
            continue
        fname = mn.group(1)
        if fname in seen:
            continue
        fdef = extract_function_def(src[max(0, m.start() - 300):], fname)
        if fdef and token in fdef:
            seen.add(fname)
            results.append((fname, fdef))
    return results


def check_no_syncthreads_inside_hh_gqa_guard(body: str, rule_prefix: str) -> List[Finding]:
    """Static check ensuring no `__syncthreads()` sits inside an `if (...hh < gqa...)` branch."""
    findings: List[Finding] = []
    pat = re.compile(r"\bif\s*\(")
    pos = 0
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        lp = body.find("(", m.start())
        rp = find_balanced(body, lp, "(", ")")
        if rp < 0:
            break
        cond = body[lp + 1:rp]
        pos = rp + 1
        if re.search(r"\b(?:e?p?hh|active_h|valid_h)\b", cond) and ("gqa" in cond or "active_h" in cond or "valid_h" in cond):
            # Look at the controlled statement
            k = rp + 1
            while k < len(body) and body[k] in " \t\r\n":
                k += 1
            if k < len(body) and body[k] == "{":
                cb = find_balanced(body, k, "{", "}")
                if cb > k:
                    blk = body[k:cb + 1]
                    if "__syncthreads()" in blk:
                        findings.append(
                            Finding(
                                f"{rule_prefix}_SYNCTHREADS_IN_DIVERGENT_HH_GUARD",
                                f"__syncthreads() found inside divergent head guard `if ({cond.strip()})` -> warp/block deadlock!",
                            )
                        )
    return findings


# ---------------------------------------------------------------------------
# Compiler helper for Live C++20 ASan+UBSan execution
# ---------------------------------------------------------------------------

def compile_and_run_cpp20(code: str, tag: str, timeout: int = 30, extra_flags: Sequence[str] = ()) -> Tuple[int, str, str]:
    cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
    with tempfile.TemporaryDirectory(prefix=f"r21b_{tag}_") as td:
        src_p = Path(td) / f"{tag}.cpp"
        bin_p = Path(td) / f"{tag}.bin"
        src_p.write_text(code, encoding="utf-8")
        cmd = [
            cxx, "-std=c++20", "-O2", "-g", "-ffp-contract=off",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-pthread", *extra_flags,
            str(src_p), "-o", str(bin_p),
        ]
        cp = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
        if cp.returncode != 0:
            return -100, cp.stdout, f"COMPILE_FAIL (rc={cp.returncode}):\n{cp.stderr[-3000:]}"
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        try:
            rp = subprocess.run([str(bin_p)], text=True, capture_output=True, env=env, timeout=timeout)
            return rp.returncode, rp.stdout, rp.stderr
        except subprocess.TimeoutExpired:
            return -200, "", f"TIMEOUT after {timeout}s (likely divergent __syncthreads() barrier deadlock!)"


# ---------------------------------------------------------------------------
# R1 Auditors & Live 128-Thread ASan+UBSan QSA Non-8-GQA Simulator
# ---------------------------------------------------------------------------

Q4_HEADS_OK_HARNESS_TMPL = r"""
#include <cstdio>
#include <cstdlib>

__FN_HEADS_OK__

struct Case { int h; int kv; bool expect; };
int main() {
    const Case cases[] = {
        {16, 2, true},
        {8,  1, true},
        {6,  1, true},
        {4,  2, true},
        {5,  2, false},
        {10, 1, false},
        {0,  1, false},
        {9,  1, false},
        {16, 0, false},
        {6,  2, false},
        {4,  1, false},
        {12, 2, false},
        {8,  2, false},
        {-6, 1, false},
        {1,  0, false},
        {0,  0, false},
    };
    int fails = 0;
    for (const auto& c : cases) {
        const bool got = q4_prep_fp16_heads_ok(c.h, c.kv);
        if (got != c.expect) {
            std::printf("HEADS_OK_MISMATCH h=%d kv=%d got=%d expect=%d\n", c.h, c.kv, int(got), int(c.expect));
            ++fails;
        }
    }
    if (fails == 0) std::printf("HEADS_OK_ALL_PASS\n");
    return fails ? 1 : 0;
}
"""

ATTEND_GUARD_HARNESS_TMPL = r"""
#include <cstdio>
#include <cstdlib>

struct Fp16Seqs { static constexpr int kMax = 32; int n = 2; };

__GQA_HELPER_FN__

static bool guard_rejects(int heads, int kv_heads) {
    const void* query = (const void*)0x1000;
    const void* k_fp16 = (const void*)0x2000;
    const void* v_fp16 = (const void*)0x3000;
    const void* output = (const void*)0x4000;
    const void* ids = (const void*)0x5000;
    const void* counts = (const void*)0x6000;
    const void* at = nullptr;
    const long long pos = 4;
    const int tokens = 2;
    const int capacity = 64;
    const int max_keys = 64;
    Fp16Seqs seqs{};
    (void)query; (void)k_fp16; (void)v_fp16; (void)output;
    (void)ids; (void)counts; (void)at; (void)pos; (void)tokens;
    (void)capacity; (void)max_keys; (void)seqs;
    return (__COND_EXPR__);
}

struct Case { int h; int kv; bool expect_ok; };
int main() {
    const Case cases[] = {
        {16, 2, true},
        {8,  1, true},
        {6,  1, true},
        {4,  2, true},
        {1,  1, true},
        {2,  2, true},
        {8,  2, true},
        {12, 2, true},
        {9,  1, false},
        {5,  2, false},
        {10, 1, false},
        {0,  1, false},
        {8,  0, false},
        {16, 1, false},
        {-6, 1, false},
        {6, -1, false},
    };
    int fails = 0;
    for (const auto& c : cases) {
        const bool ok = !guard_rejects(c.h, c.kv);
        if (ok != c.expect_ok) {
            std::printf("GUARD_MISMATCH[%s] h=%d kv=%d got_ok=%d expect_ok=%d\n",
                        "__FN_TAG__", c.h, c.kv, int(ok), int(c.expect_ok));
            ++fails;
        }
    }
    if (fails == 0) std::printf("GUARD_PASS[%s]\n", "__FN_TAG__");
    return fails ? 1 : 0;
}
"""

DISPATCH_HEADS_HARNESS_TMPL = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

__DISPATCH_HELPER_FN__

int main(int argc, char** argv) {
    if (argc == 3) {
        const int h = std::atoi(argv[1]);
        const int kv = std::atoi(argv[2]);
        int got_h = -1, got_kv = -1;
        fp16_dispatch_heads(h, kv, "probe", [&](auto hc, auto kvc) {
            got_h = decltype(hc)::value;
            got_kv = decltype(kvc)::value;
        });
        std::printf("DISPATCHED %d %d\n", got_h, got_kv);
        return 0;
    }
    struct ValidCase { int h; int kv; };
    const ValidCase valids[] = {{16, 2}, {8, 1}, {6, 1}, {4, 2}};
    for (const auto& c : valids) {
        int gh = -1, gkv = -1;
        fp16_dispatch_heads(c.h, c.kv, "valid_test", [&](auto hc, auto kvc) {
            gh = decltype(hc)::value;
            gkv = decltype(kvc)::value;
        });
        if (gh != c.h || gkv != c.kv) {
            std::printf("DISPATCH_MISMATCH (%d,%d) -> (%d,%d)\n", c.h, c.kv, gh, gkv);
            return 1;
        }
    }
    std::printf("DISPATCH_VALIDS_PASS\n");
    return 0;
}
"""


def _extract_attend_guard_cond(fn_body: str) -> Optional[str]:
    """Extract the boolean condition inside the first `if (...) { ... std::abort(); }` guard."""
    pos = 0
    while True:
        m = re.search(r"\bif\s*\(", fn_body[pos:])
        if not m:
            return None
        lp = pos + m.start() + fn_body[pos + m.start():].find("(")
        rp = find_balanced(fn_body, lp, "(", ")")
        if rp < 0:
            return None
        cond = fn_body[lp + 1:rp]
        k = rp + 1
        while k < len(fn_body) and fn_body[k] in " \t\r\n":
            k += 1
        if k < len(fn_body) and fn_body[k] == "{":
            cb = find_balanced(fn_body, k, "{", "}")
            if cb > k and "abort()" in fn_body[k:cb + 1]:
                if "heads" in cond and "kv_heads" in cond:
                    return cond
                if re.search(r"\bgqa_ok\b", cond):
                    mg = re.search(r"\bconst\s+bool\s+gqa_ok\s*=\s*([^;]+);", fn_body[:lp])
                    if mg:
                        expanded = re.sub(r"\bgqa_ok\b", f"({mg.group(1).strip()})", cond)
                        if "heads" in expanded and "kv_heads" in expanded:
                            return expanded
        pos = rp + 1


def audit_r1_qsa_static_and_host(qwen4_src: str, qsa_src: str) -> List[Finding]:
    findings: List[Finding] = []
    # 1. qwen4_hip.cpp::q4_prep_fp16_heads_ok live C++20 table check
    q4_hip, errs_q4 = preprocess_mode(qwen4_src, "HIP_CXX_HOST")
    if errs_q4:
        findings.append(Finding("R1_QWEN4_PP_ERR", "; ".join(errs_q4)))
        return findings
    fn_ok = extract_function_def(q4_hip, "q4_prep_fp16_heads_ok")
    if not fn_ok:
        findings.append(Finding("R1_Q4_HEADS_OK_MISSING", "q4_prep_fp16_heads_ok not found in qwen4_hip.cpp"))
    else:
        code = Q4_HEADS_OK_HARNESS_TMPL.replace("__FN_HEADS_OK__", fn_ok)
        rc, out, err = compile_and_run_cpp20(code, "q4_heads_ok")
        if rc != 0 or "HEADS_OK_ALL_PASS" not in out:
            findings.append(Finding("R1_Q4_HEADS_OK_FAIL", f"rc={rc}\nout={out}\nerr={err}"))

    # 2. qsa_fp16_musa.hip 4-mode preprocessing
    views: Dict[str, str] = {}
    for mname in ("HIP_DEVICE", "HIP_CXX_HOST", "MUSA_DEVICE", "MUSA_CXX_HOST"):
        v, errs = preprocess_mode(qsa_src, mname)
        if errs:
            findings.append(Finding("R1_QSA_PP_ERR", f"{mname}: {errs}"))
        views[mname] = v
    if any(f.rule == "R1_QSA_PP_ERR" for f in findings):
        return findings

    # 3. Verify all 4 prep dispatch families cover <16,2>, <8,1>, <6,1>, <4,2>
    # Accepts either direct explicit <nh, nkv> launches OR a DRY generic dispatcher `fp16_dispatch_heads`
    # verified live via C++20 subprocess CCT (valid geometries dispatch exact compile-time tags, invalid SIGABRT).
    dispatch_helper_ok = False
    fn_disp_helper = extract_function_def(views["HIP_CXX_HOST"], "fp16_dispatch_heads")
    if fn_disp_helper:
        cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
        with tempfile.TemporaryDirectory(prefix="r21b_disp_heads_") as td:
            sp = Path(td) / "disp.cpp"
            bp = Path(td) / "disp.bin"
            sp.write_text(
                DISPATCH_HEADS_HARNESS_TMPL.replace("__DISPATCH_HELPER_FN__", fn_disp_helper),
                encoding="utf-8",
            )
            cp = subprocess.run(
                [cxx, "-std=c++20", "-O2", str(sp), "-o", str(bp)],
                text=True, capture_output=True, timeout=60,
            )
            if cp.returncode != 0:
                findings.append(Finding("R1_QSA_DISPATCH_HELPER_COMPILE_FAIL", cp.stderr[-1500:]))
            else:
                rp = subprocess.run([str(bp)], text=True, capture_output=True, timeout=15)
                if rp.returncode != 0 or "DISPATCH_VALIDS_PASS" not in rp.stdout:
                    findings.append(Finding("R1_QSA_DISPATCH_HELPER_VALID_FAIL", f"rc={rp.returncode} out={rp.stdout}"))
                else:
                    bad_abort_ok = True
                    for bh, bkv in ((5, 2), (10, 1), (0, 1), (9, 1), (16, 0), (6, 2), (4, 1)):
                        brp = subprocess.run([str(bp), str(bh), str(bkv)], text=True, capture_output=True, timeout=10)
                        if brp.returncode == 0 or "DISPATCHED" in brp.stdout:
                            findings.append(
                                Finding(
                                    "R1_QSA_DISPATCH_HELPER_FAIL_OPEN",
                                    f"fp16_dispatch_heads accepted invalid ({bh},{bkv}) rc={brp.returncode} out={brp.stdout}",
                                )
                            )
                            bad_abort_ok = False
                    dispatch_helper_ok = bad_abort_ok

    prep_checks = [
        ("q4_prep_fp16_musa", "q4_prep_fp16_musa_kernel", "HIP_CXX_HOST"),
        ("q4_prep_fp16_window_musa", "q4_prep_fp16_window_musa_kernel", "HIP_CXX_HOST"),
        ("q4_prep_fp16_rows_host_musa", "q4_prep_fp16_rows_host4_musa_kernel", "HIP_CXX_HOST"),
        ("q4_prep_fp16_rows_host_musa", "q4_prep_fp16_rows_host16_hip_kernel", "HIP_CXX_HOST"),
        ("q4_prep_fp16_musa", "q4_prep_fp16_musa_kernel", "MUSA_CXX_HOST"),
        ("q4_prep_fp16_rows_host_musa", "q4_prep_fp16_rows_host4_musa_kernel", "MUSA_CXX_HOST"),
    ]
    for fn_name, kern_name, mname in prep_checks:
        fdef = extract_function_def(views[mname], fn_name)
        if not fdef:
            findings.append(Finding("R1_QSA_PREP_FN_MISSING", f"{fn_name} missing in {mname}"))
            continue
        # Generic DRY dispatcher path: calls fp16_dispatch_heads(...) and instantiates kern_name<NH, NKV>
        uses_generic = (
            dispatch_helper_ok
            and "fp16_dispatch_heads(" in fdef
            and bool(re.search(rf"\b{re.escape(kern_name)}\s*<\s*[A-Za-z_]\w*\s*,\s*[A-Za-z_]\w*\s*>", fdef))
        )
        if uses_generic:
            continue
        # MUSA TP2 intentionally keeps fp16_heads_is_half (<16,2>, <8,1>); TP3 (<6,1>, <4,2>) is HIP.
        req_geoms = ((16, 2), (8, 1)) if mname == "MUSA_CXX_HOST" else ((16, 2), (8, 1), (6, 1), (4, 2))
        for nh, nkv in req_geoms:
            if not re.search(rf"\b{re.escape(kern_name)}\s*<\s*{nh}\s*,\s*{nkv}\s*>", fdef):
                findings.append(
                    Finding(
                        "R1_QSA_PREP_GEOM_MISSING",
                        f"{mname}::{fn_name} missing dispatch to {kern_name}<{nh}, {nkv}>",
                    )
                )

    # 4. Verify all 3 attend_fp16_* guards via live C++20 truth table
    fn_gqa_helper = extract_function_def(views["HIP_CXX_HOST"], "fp16_gqa_valid") or ""
    for fn_name in ("attend_fp16_dense_musa", "attend_fp16_selected_musa", "attend_fp16_seqs_musa"):
        fdef = extract_function_def(views["HIP_CXX_HOST"], fn_name)
        if not fdef:
            findings.append(Finding("R1_QSA_ATTEND_FN_MISSING", f"{fn_name} missing in HIP_CXX_HOST"))
            continue
        cond = _extract_attend_guard_cond(fdef)
        if not cond:
            findings.append(Finding("R1_QSA_ATTEND_GUARD_MISSING", f"{fn_name} missing heads/kv_heads guard"))
            continue
        if re.search(r"heads\s*!=\s*kv_heads\s*\*\s*8", cond):
            findings.append(Finding("R1_QSA_ATTEND_GUARD_STILL_8X", f"{fn_name} guard still hardcodes heads != kv_heads * 8"))
        code = (
            ATTEND_GUARD_HARNESS_TMPL
            .replace("__GQA_HELPER_FN__", fn_gqa_helper)
            .replace("__COND_EXPR__", cond)
            .replace("__FN_TAG__", fn_name)
        )
        rc, out, err = compile_and_run_cpp20(code, f"guard_{fn_name}")
        if rc != 0 or f"GUARD_PASS[{fn_name}]" not in out:
            findings.append(Finding("R1_QSA_ATTEND_GUARD_FAIL", f"{fn_name} guard failed:\n{out}\n{err}"))

    # 5. Dual-view (HIP_DEVICE + MUSA_DEVICE) audit of ov_fp16_scan_core & ov_fp16_qhead_direct1_core
    for mname in ("HIP_DEVICE", "MUSA_DEVICE"):
        scan_fn = extract_function_def(views[mname], "ov_fp16_scan_core")
        if not scan_fn:
            findings.append(Finding("R1_OV_SCAN_MISSING", f"ov_fp16_scan_core missing in {mname}"))
        else:
            if re.search(r"\bkh\s*\*\s*8\b", scan_fn):
                findings.append(Finding("R1_OV_SCAN_KH_MUL8_RESIDUAL", f"{mname}::ov_fp16_scan_core still hardcodes `kh * 8`"))
            if not re.search(r"\bgqa\b", scan_fn) and not re.search(r"heads\s*/\s*kv_heads", scan_fn):
                findings.append(Finding("R1_OV_SCAN_NO_GQA_GENERALIZATION", f"{mname}::ov_fp16_scan_core lacks dynamic heads/kv_heads"))
            findings.extend(check_no_syncthreads_inside_hh_gqa_guard(scan_fn, f"R1_OV_SCAN_{mname}"))

        d1_fn = extract_function_def(views[mname], "ov_fp16_qhead_direct1_core")
        if not d1_fn:
            findings.append(Finding("R1_OV_DIRECT1_MISSING", f"ov_fp16_qhead_direct1_core missing in {mname}"))
        else:
            # Must not unconditionally compute `kh = head_idx >> 3;`
            if re.search(r"\bconst\s+int\s+kh\s*=\s*head_idx\s*>>\s*3\s*;", d1_fn):
                findings.append(
                    Finding(
                        "R1_OV_DIRECT1_KH_SHR3_RESIDUAL",
                        f"{mname}::ov_fp16_qhead_direct1_core still hardcodes `kh = head_idx >> 3;` (breaks (4,2) head_idx=2,3!)",
                    )
                )

    return findings


QSA_128T_SIM_TMPL = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __restrict__
#define __shared__

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct dim3_sim { unsigned x, y, z; };
struct __half2 { uint16_t lo, hi; };

static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
using std::isfinite;
using std::isnan;
static inline float r21b_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf r21b_rsqrtf

static inline uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m = (m | 0x00800000u) >> (1 - e);
        return uint16_t(s | ((m + 0x00001000u) >> 13));
    }
    if (e >= 31) return uint16_t(s | 0x7C00u);
    uint32_t r = m + 0x00001000u;
    if (r & 0x00800000u) { r = 0; ++e; if (e >= 31) return uint16_t(s | 0x7C00u); }
    return uint16_t(s | (uint32_t(e) << 10) | (r >> 13));
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline float2 __half22float2(__half2 h) {
    return {f16_bits_to_f32(h.lo), f16_bits_to_f32(h.hi)};
}

// 128-thread CTA simulation context with 4 x 32-lane wave shuffle barriers
struct Cta128 {
    std::barrier<> blk_bar{128};
    std::barrier<> wave_bar[4] = {std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
    uint32_t shfl_u32[4][32] = {};
    float shfl_f32[4][32] = {};
};

static thread_local Cta128* g_cta = nullptr;
static thread_local dim3_sim threadIdx = {0, 0, 0};

static inline void __syncthreads() { g_cta->blk_bar.arrive_and_wait(); }

static inline uint32_t __shfl_xor(uint32_t v, int mask, int = 32) {
    const int w = int(threadIdx.x) >> 5;
    const int l = int(threadIdx.x) & 31;
    g_cta->shfl_u32[w][l] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    const uint32_t r = g_cta->shfl_u32[w][l ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}

static inline float __shfl_xor(float v, int mask, int = 32) {
    const int w = int(threadIdx.x) >> 5;
    const int l = int(threadIdx.x) & 31;
    g_cta->shfl_f32[w][l] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    const float r = g_cta->shfl_f32[w][l ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}

constexpr int kHeadDim = 256;
constexpr int kTileKeys = 16;
constexpr int kFp16RecordFloats = 258;

static inline float fp16_expf(float x) { return std::exp(x); }
static inline float fp16_rcpf(float x) { return 1.0f / x; }
static inline float fp16_sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline int fp16_float2int_rn(float x) { return int(std::rintf(x)); }
static inline int fp16_fresh_tid() { return int(threadIdx.x); }

static inline uint32_t fp16_hip_shfl_xor_u32(uint32_t u, int mask) { return __shfl_xor(u, mask, 32); }
static inline float fp16_hip_shfl_xor_f32(float v, int mask) { return __shfl_xor(v, mask, 32); }
static inline float fp16_hip_wave32_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 16); v += fp16_hip_shfl_xor_f32(v, 8);
    v += fp16_hip_shfl_xor_f32(v, 4);  v += fp16_hip_shfl_xor_f32(v, 2);
    v += fp16_hip_shfl_xor_f32(v, 1);  return v;
}
static inline float fp16_hip_wave32_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 16)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));  v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));  return v;
}
static inline uint32_t fp16_hip_wave32_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 16); v += fp16_hip_shfl_xor_u32(v, 8);
    v += fp16_hip_shfl_xor_u32(v, 4);  v += fp16_hip_shfl_xor_u32(v, 2);
    v += fp16_hip_shfl_xor_u32(v, 1);  return v;
}
static inline float fp16_hip_sub16_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 8); v += fp16_hip_shfl_xor_f32(v, 4);
    v += fp16_hip_shfl_xor_f32(v, 2); v += fp16_hip_shfl_xor_f32(v, 1);
    return v;
}
static inline float fp16_hip_sub16_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}
static inline uint32_t fp16_hip_sub16_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 8); v += fp16_hip_shfl_xor_u32(v, 4);
    v += fp16_hip_shfl_xor_u32(v, 2); v += fp16_hip_shfl_xor_u32(v, 1);
    return v;
}

struct Fp16ScanSmem {
    union {
        struct { alignas(16) uint4 kbuf[8][32]; } k_load;
        struct { alignas(16) float red[4][128]; } k_phase;
        struct { alignas(16) uint4 vbuf[8][32]; } v_phase;
    } stage;
    alignas(16) float weights[kTileKeys][8];
    float2 s_ts[8];
    float shrink[8];
    int32_t s_ids[kTileKeys];
};

static inline float2 fp16_unpack_h2(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

static inline float fp16_dot16_split(float4 q0, float4 q1, float4 q2, float4 q3,
                                     const uint4* kv_row, int l16) {
    float s = 0.0f;
    {
        const uint4 vlo = kv_row[l16];
        const float2 a = fp16_unpack_h2(vlo.x); s = fmaf(q0.x, a.x, s); s = fmaf(q0.y, a.y, s);
        const float2 b = fp16_unpack_h2(vlo.y); s = fmaf(q0.z, b.x, s); s = fmaf(q0.w, b.y, s);
        const float2 c = fp16_unpack_h2(vlo.z); s = fmaf(q1.x, c.x, s); s = fmaf(q1.y, c.y, s);
        const float2 d = fp16_unpack_h2(vlo.w); s = fmaf(q1.z, d.x, s); s = fmaf(q1.w, d.y, s);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 a = fp16_unpack_h2(vhi.x); s = fmaf(q2.x, a.x, s); s = fmaf(q2.y, a.y, s);
        const float2 b = fp16_unpack_h2(vhi.y); s = fmaf(q2.z, b.x, s); s = fmaf(q2.w, b.y, s);
        const float2 c = fp16_unpack_h2(vhi.z); s = fmaf(q3.x, c.x, s); s = fmaf(q3.y, c.y, s);
        const float2 d = fp16_unpack_h2(vhi.w); s = fmaf(q3.z, d.x, s); s = fmaf(q3.w, d.y, s);
    }
    return s;
}

static inline void fp16_fma16_split(float4& a0, float4& a1, float4& a2, float4& a3,
                                    float w, const uint4* kv_row, int l16) {
    {
        const uint4 vlo = kv_row[l16];
        const float2 p = fp16_unpack_h2(vlo.x); a0.x = fmaf(w, p.x, a0.x); a0.y = fmaf(w, p.y, a0.y);
        const float2 q = fp16_unpack_h2(vlo.y); a0.z = fmaf(w, q.x, a0.z); a0.w = fmaf(w, q.y, a0.w);
        const float2 r = fp16_unpack_h2(vlo.z); a1.x = fmaf(w, r.x, a1.x); a1.y = fmaf(w, r.y, a1.y);
        const float2 t = fp16_unpack_h2(vlo.w); a1.z = fmaf(w, t.x, a1.z); a1.w = fmaf(w, t.y, a1.w);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 p = fp16_unpack_h2(vhi.x); a2.x = fmaf(w, p.x, a2.x); a2.y = fmaf(w, p.y, a2.y);
        const float2 q = fp16_unpack_h2(vhi.y); a2.z = fmaf(w, q.x, a2.z); a2.w = fmaf(w, q.y, a2.w);
        const float2 r = fp16_unpack_h2(vhi.z); a3.x = fmaf(w, r.x, a3.x); a3.y = fmaf(w, r.y, a3.y);
        const float2 t = fp16_unpack_h2(vhi.w); a3.z = fmaf(w, t.x, a3.z); a3.w = fmaf(w, t.y, a3.w);
    }
}

static inline uint32_t fp16_pack4_u8(float4 v, float inv, bool nz, uint32_t& lsum) {
    if (!nz) { lsum += 4u * 128u; return 0x80808080u; }
    auto q1 = [&](float x) -> uint32_t {
        int q = fp16_float2int_rn(x * inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        const uint32_t u = uint32_t(q + 128);
        lsum += u;
        return u;
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}

// ---- Verbatim extracted HIP_DEVICE functions under test ----
__SCAN_CORE_FN__

__DIRECT1_CORE_FN__
// ---- End extracted functions ----

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static float rand_f(uint32_t& rng, float lo, float hi) {
    return lo + (hi - lo) * (float(xorshift32(rng) & 0xFFFFFFu) / 16777216.0f);
}

struct GoldenHead {
    double top;
    double sum;
    double unnorm[256];
    double norm[256];
};

static GoldenHead compute_golden_head(const float* q_h, const uint16_t* kc, const uint16_t* vc,
                                      int kv_heads, int kh, int beg, int end, float scale,
                                      const int32_t* sel_ids) {
    GoldenHead g{};
    g.top = -INFINITY;
    g.sum = 0.0;
    for (int d = 0; d < 256; ++d) { g.unnorm[d] = 0.0; g.norm[d] = 0.0; }
    std::vector<double> scs;
    std::vector<int> kids;
    for (int p = beg; p < end; ++p) {
        int kid = sel_ids ? sel_ids[p] : p;
        if (kid < 0) continue;
        double dot = 0.0;
        const uint16_t* krow = kc + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u;
        for (int d = 0; d < 256; ++d) dot += double(q_h[d]) * double(f16_bits_to_f32(krow[d]));
        double sv = dot * double(scale);
        if (sv > g.top) g.top = sv;
        scs.push_back(sv);
        kids.push_back(kid);
    }
    if (kids.empty()) return g;
    for (size_t i = 0; i < kids.size(); ++i) {
        double w = std::exp(scs[i] - g.top);
        g.sum += w;
        const uint16_t* vrow = vc + (size_t(kids[i]) * size_t(kv_heads) + size_t(kh)) * 256u;
        for (int d = 0; d < 256; ++d) g.unnorm[d] += w * double(f16_bits_to_f32(vrow[d]));
    }
    for (int d = 0; d < 256; ++d) g.norm[d] = (g.sum > 0.0) ? (g.unnorm[d] / g.sum) : 0.0;
    return g;
}

static bool verify_ph128_head(const char* tag, const uint8_t* ph128_base,
                              int total_rows, int row_idx, int heads, int h,
                              const GoldenHead& gh, const float* qg_row_h) {
    const size_t n_in_ph = size_t(heads) * 256u;
    const size_t n_heads_ph = size_t(heads) * 2u;
    const uint8_t* got_u8 = ph128_base + size_t(row_idx) * n_in_ph + size_t(h) * 256u;
    const float* h_scale = reinterpret_cast<const float*>(ph128_base + size_t(total_rows) * n_in_ph);
    const int32_t* h_bias = reinterpret_cast<const int32_t*>(
        ph128_base + size_t(total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));

    for (int sub = 0; sub < 2; ++sub) {
        double vals[128];
        double am = 0.0;
        for (int d = 0; d < 128; ++d) {
            double gate = 1.0 / (1.0 + std::exp(-double(qg_row_h[256 + sub * 128 + d])));
            vals[d] = gh.norm[sub * 128 + d] * gate;
            am = std::max(am, std::fabs(vals[d]));
        }
        const size_t slot = size_t(row_idx) * n_heads_ph + size_t(h * 2 + sub);
        const float ref_sc = (am > 0.0) ? float(am / 127.0) : 0.0f;
        const float got_sc = h_scale[slot];
        if (std::fabs(got_sc - ref_sc) > 2e-5f * std::max(1.0f, std::fabs(ref_sc))) {
            std::printf("PH128_SCALE_FAIL[%s] h=%d sub=%d got=%.7g ref=%.7g\n", tag, h, sub, got_sc, ref_sc);
            return false;
        }
        uint32_t sum_got_u8 = 0u;
        for (int d = 0; d < 128; ++d) {
            const uint8_t g = got_u8[sub * 128 + d];
            sum_got_u8 += g;
            int ref_q = (am > 0.0) ? int(std::rintf(float(vals[d] * (127.0 / am)))) : 0;
            ref_q = std::max(-127, std::min(127, ref_q));
            const int ref_u = ref_q + 128;
            if (std::abs(int(g) - ref_u) > 1) {
                std::printf("PH128_CODE_FAIL[%s] h=%d sub=%d d=%d got=%u ref=%d\n", tag, h, sub, d, g, ref_u);
                return false;
            }
        }
        const int32_t expect_bias = int32_t(131072u - (sum_got_u8 << 3));
        if (h_bias[slot] != expect_bias) {
            std::printf("PH128_BIAS_FAIL[%s] h=%d sub=%d got=%d expect=%d\n",
                        tag, h, sub, h_bias[slot], expect_bias);
            return false;
        }
    }
    return true;
}

static bool test_scan_case(const char* tag, int heads, int kv_heads, int n_keys,
                           int splits, bool direct_split1, bool do_ph128, bool selected,
                           uint32_t seed) {
    const int gqa = heads / kv_heads;
    const float scale = 0.0625f;
    uint32_t rng = seed;

    // Tight heap allocations (exact element counts -> ASan redzones immediately catch ANY OOB!)
    auto q_row = std::make_unique<float[]>(size_t(heads) * 256u);
    for (int h = 0; h < heads; ++h) {
        const float bias = float((h % 2 == 0) ? 1 : -1) * (0.25f + 0.15f * float(h));
        for (int d = 0; d < 256; ++d) {
            q_row[size_t(h) * 256u + size_t(d)] = rand_f(rng, -0.7f, 0.7f) + bias * 0.1f;
        }
    }

    const int kv_rows = selected ? (n_keys + 5) : std::max(1, n_keys);
    auto kc = std::make_unique<uint16_t[]>(size_t(kv_rows) * size_t(kv_heads) * 256u);
    auto vc = std::make_unique<uint16_t[]>(size_t(kv_rows) * size_t(kv_heads) * 256u);
    for (int k = 0; k < kv_rows; ++k) {
        for (int kv = 0; kv < kv_heads; ++kv) {
            // Make kv=0 and kv=1 strongly opposite-signed and 8x distinct so wrong kh explodes immediately!
            const float sign_v = (kv == 0) ? 1.0f : -8.0f;
            for (int d = 0; d < 256; ++d) {
                const float kv_k = sign_v * rand_f(rng, -0.5f, 0.5f);
                const float kv_v = sign_v * (0.4f + rand_f(rng, -0.3f, 0.3f));
                const size_t idx = (size_t(k) * size_t(kv_heads) + size_t(kv)) * 256u + size_t(d);
                kc[idx] = f32_to_f16_bits(kv_k);
                vc[idx] = f32_to_f16_bits(kv_v);
            }
        }
    }

    std::unique_ptr<int32_t[]> sel_ids;
    if (selected) {
        sel_ids = std::make_unique<int32_t[]>(size_t(n_keys));
        for (int i = 0; i < n_keys; ++i) {
            sel_ids[size_t(i)] = (i % 5 == 3) ? -1 : ((i * 3 + 1) % kv_rows);
        }
    }

    const int stride = splits * kFp16RecordFloats;
    const float kCanary = -77777.5f;
    auto rec = std::make_unique<float[]>(size_t(heads) * size_t(stride));
    std::fill_n(rec.get(), size_t(heads) * size_t(stride), kCanary);
    auto out_row = std::make_unique<float[]>(size_t(heads) * 256u);
    std::fill_n(out_row.get(), size_t(heads) * 256u, kCanary);

    const int total_rows = 3;
    const int row_idx = 1; // middle row: detects clobbering row 0 or row 2!
    const size_t n_in_ph = size_t(heads) * 256u;
    const size_t n_heads_ph = size_t(heads) * 2u;
    const size_t ph_bytes = size_t(total_rows) * (n_in_ph + n_heads_ph * (sizeof(float) + sizeof(int32_t)));
    auto qg_gate = std::make_unique<float[]>(size_t(total_rows) * size_t(heads) * 512u);
    for (size_t i = 0; i < size_t(total_rows) * size_t(heads) * 512u; ++i) {
        qg_gate[i] = rand_f(rng, -3.5f, 3.5f);
    }
    auto ph128_out = std::make_unique<uint8_t[]>(ph_bytes);
    std::memset(ph128_out.get(), 0xA5, ph_bytes);

    for (int kh = 0; kh < kv_heads; ++kh) {
        for (int sp = 0; sp < splits; ++sp) {
            Fp16ScanSmem sm{};
            std::memset(&sm, 0xCC, sizeof(sm)); // poison SMEM before CTA run
            Cta128 cta;
            std::vector<std::thread> ths;
            ths.reserve(128);
            for (int t = 0; t < 128; ++t) {
                ths.emplace_back([&, t]() {
                    g_cta = &cta;
                    threadIdx = {unsigned(t), 0, 0};
                    if (selected) {
                        if (direct_split1) {
                            ov_fp16_scan_core<true, true>(
                                sm, q_row.get(), kc.get(), vc.get(), nullptr, out_row.get(),
                                heads, kv_heads, kh, sp, splits, stride, n_keys, scale, sel_ids.get(),
                                do_ph128 ? qg_gate.get() : nullptr,
                                do_ph128 ? ph128_out.get() : nullptr,
                                do_ph128 ? total_rows : 0, do_ph128 ? row_idx : 0);
                        } else {
                            ov_fp16_scan_core<true, false>(
                                sm, q_row.get(), kc.get(), vc.get(), rec.get(), out_row.get(),
                                heads, kv_heads, kh, sp, splits, stride, n_keys, scale, sel_ids.get(),
                                nullptr, nullptr, 0, 0);
                        }
                    } else {
                        if (direct_split1) {
                            ov_fp16_scan_core<false, true>(
                                sm, q_row.get(), kc.get(), vc.get(), nullptr, out_row.get(),
                                heads, kv_heads, kh, sp, splits, stride, n_keys, scale, nullptr,
                                do_ph128 ? qg_gate.get() : nullptr,
                                do_ph128 ? ph128_out.get() : nullptr,
                                do_ph128 ? total_rows : 0, do_ph128 ? row_idx : 0);
                        } else {
                            ov_fp16_scan_core<false, false>(
                                sm, q_row.get(), kc.get(), vc.get(), rec.get(), out_row.get(),
                                heads, kv_heads, kh, sp, splits, stride, n_keys, scale, nullptr,
                                nullptr, nullptr, 0, 0);
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
    }

    // Compare against CPU FP64 golden for every head in [0..heads-1]
    const int chunk = (n_keys > 0) ? ((n_keys + splits - 1) / splits) : 0;
    for (int h = 0; h < heads; ++h) {
        const int kh = h / gqa;
        if (!direct_split1) {
            for (int sp = 0; sp < splits; ++sp) {
                const int beg = sp * chunk;
                const int end = (beg < n_keys) ? std::min(n_keys, beg + chunk) : beg;
                const GoldenHead gh = compute_golden_head(
                    q_row.get() + size_t(h) * 256u, kc.get(), vc.get(),
                    kv_heads, kh, beg, end, scale, sel_ids ? sel_ids.get() : nullptr);
                const float* got = rec.get() + size_t(h) * size_t(stride) + size_t(sp) * size_t(kFp16RecordFloats);
                if (gh.sum == 0.0) {
                    if (got[1] != 0.0f) {
                        std::printf("REC_EMPTY_FAIL[%s] h=%d sp=%d got_sum=%.6g\n", tag, h, sp, got[1]);
                        return false;
                    }
                } else {
                    if (std::fabs(double(got[0]) - gh.top) > 5e-4 || std::fabs(double(got[1]) - gh.sum) > 2e-3 * std::max(1.0, gh.sum)) {
                        std::printf("REC_TS_FAIL[%s] h=%d sp=%d top=(%.6g vs %.6g) sum=(%.6g vs %.6g)\n",
                                    tag, h, sp, got[0], gh.top, got[1], gh.sum);
                        return false;
                    }
                    double max_e = 0.0;
                    for (int d = 0; d < 256; ++d) {
                        max_e = std::max(max_e, std::fabs(double(got[2 + d]) - gh.unnorm[d]));
                    }
                    if (max_e > 3e-3 * std::max(1.0, gh.sum)) {
                        std::printf("REC_ACC_FAIL[%s] h=%d sp=%d max_e=%.6g\n", tag, h, sp, max_e);
                        return false;
                    }
                }
            }
        } else {
            const GoldenHead gh = compute_golden_head(
                q_row.get() + size_t(h) * 256u, kc.get(), vc.get(),
                kv_heads, kh, 0, n_keys, scale, sel_ids ? sel_ids.get() : nullptr);
            if (!do_ph128) {
                const float* got = out_row.get() + size_t(h) * 256u;
                double max_e = 0.0;
                for (int d = 0; d < 256; ++d) max_e = std::max(max_e, std::fabs(double(got[d]) - gh.norm[d]));
                if (max_e > 5e-4) {
                    std::printf("OUT_FAIL[%s] h=%d max_e=%.6g got0=%.6g ref0=%.6g\n",
                                tag, h, max_e, got[0], gh.norm[0]);
                    return false;
                }
            } else {
                const float* qg_h = qg_gate.get() + (size_t(row_idx) * size_t(heads) + size_t(h)) * 512u;
                if (!verify_ph128_head(tag, ph128_out.get(), total_rows, row_idx, heads, h, gh, qg_h)) {
                    return false;
                }
            }
        }
    }

    // Verify untargeted rows 0 and 2 of ph128_out stayed 100% poisoned (0xA5)
    if (direct_split1 && do_ph128) {
        for (int r : {0, 2}) {
            const uint8_t* p = ph128_out.get() + size_t(r) * n_in_ph;
            for (size_t i = 0; i < n_in_ph; ++i) {
                if (p[i] != 0xA5) {
                    std::printf("PH128_CLOBBER[%s] row=%d off=%zu val=0x%02x\n", tag, r, i, p[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool test_direct1_case(const char* tag, int heads, int kv_heads, int n_keys,
                              bool do_ph128, uint32_t seed) {
    const int gqa = heads / kv_heads;
    const float scale = 0.0625f;
    uint32_t rng = seed;

    auto q_row = std::make_unique<float[]>(size_t(heads) * 256u);
    for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < 256; ++d) q_row[size_t(h) * 256u + size_t(d)] = rand_f(rng, -0.6f, 0.6f);
    }
    auto kc = std::make_unique<uint16_t[]>(size_t(n_keys) * size_t(kv_heads) * 256u);
    auto vc = std::make_unique<uint16_t[]>(size_t(n_keys) * size_t(kv_heads) * 256u);
    for (int k = 0; k < n_keys; ++k) {
        for (int kv = 0; kv < kv_heads; ++kv) {
            // Opposite signs & 10x amplitude gap between kv=0 and kv=1 -> kills `kh = head_idx >> 3`!
            const float sign_v = (kv == 0) ? 1.0f : -10.0f;
            for (int d = 0; d < 256; ++d) {
                const size_t idx = (size_t(k) * size_t(kv_heads) + size_t(kv)) * 256u + size_t(d);
                kc[idx] = f32_to_f16_bits(sign_v * rand_f(rng, -0.4f, 0.4f));
                vc[idx] = f32_to_f16_bits(sign_v * (0.5f + rand_f(rng, -0.25f, 0.25f)));
            }
        }
    }
    auto out_row = std::make_unique<float[]>(size_t(heads) * 256u);
    std::fill_n(out_row.get(), size_t(heads) * 256u, -99999.0f);

    const int total_rows = 3;
    const int row_idx = 1;
    const size_t n_in_ph = size_t(heads) * 256u;
    const size_t n_heads_ph = size_t(heads) * 2u;
    const size_t ph_bytes = size_t(total_rows) * (n_in_ph + n_heads_ph * (sizeof(float) + sizeof(int32_t)));
    auto qg_gate = std::make_unique<float[]>(size_t(total_rows) * size_t(heads) * 512u);
    for (size_t i = 0; i < size_t(total_rows) * size_t(heads) * 512u; ++i) {
        qg_gate[i] = rand_f(rng, -3.0f, 3.0f);
    }
    auto ph128_out = std::make_unique<uint8_t[]>(ph_bytes);
    std::memset(ph128_out.get(), 0x5A, ph_bytes);

    for (int h = 0; h < heads; ++h) {
        Fp16ScanSmem sm{};
        std::memset(&sm, 0xEE, sizeof(sm));
        Cta128 cta;
        std::vector<std::thread> ths;
        ths.reserve(128);
        for (int t = 0; t < 128; ++t) {
            ths.emplace_back([&, t]() {
                g_cta = &cta;
                threadIdx = {unsigned(t), 0, 0};
                ov_fp16_qhead_direct1_core(
                    sm, q_row.get() + size_t(h) * 256u, kc.get(), vc.get(),
                    out_row.get() + size_t(h) * 256u, heads, kv_heads, h, n_keys, scale,
                    do_ph128 ? qg_gate.get() : nullptr,
                    do_ph128 ? ph128_out.get() : nullptr,
                    do_ph128 ? total_rows : 0, do_ph128 ? row_idx : 0);
            });
        }
        for (auto& th : ths) th.join();

        const GoldenHead gh = compute_golden_head(
            q_row.get() + size_t(h) * 256u, kc.get(), vc.get(),
            kv_heads, h / gqa, 0, n_keys, scale, nullptr);
        if (!do_ph128) {
            const float* got = out_row.get() + size_t(h) * 256u;
            double max_e = 0.0;
            for (int d = 0; d < 256; ++d) max_e = std::max(max_e, std::fabs(double(got[d]) - gh.norm[d]));
            if (max_e > 5e-4) {
                std::printf("DIRECT1_OUT_FAIL[%s] h=%d kh=%d max_e=%.6g got0=%.6g ref0=%.6g\n",
                            tag, h, h / gqa, max_e, got[0], gh.norm[0]);
                return false;
            }
        } else {
            const float* qg_h = qg_gate.get() + (size_t(row_idx) * size_t(heads) + size_t(h)) * 512u;
            if (!verify_ph128_head(tag, ph128_out.get(), total_rows, row_idx, heads, h, gh, qg_h)) {
                return false;
            }
        }
    }
    return true;
}

int main() {
    struct ScanRow {
        const char* tag; int h; int kv; int nk; int sp; bool d1; bool ph; bool sel; uint32_t seed;
    };
    const ScanRow scan_cases[] = {
        // TP3 Rank 0/2: (6, 1) — non-power-of-2 gqa=6, 2 inactive head slots per CTA!
        {"SCAN_6x1_SPLIT_K1",    6, 1,  1, 2, false, false, false, 101},
        {"SCAN_6x1_SPLIT_K16",   6, 1, 16, 2, false, false, false, 102},
        {"SCAN_6x1_SPLIT_K35",   6, 1, 35, 2, false, false, false, 103},
        {"SCAN_6x1_DIR_K7",      6, 1,  7, 1, true,  false, false, 104},
        {"SCAN_6x1_PH128_K1",    6, 1,  1, 1, true,  true,  false, 105},
        {"SCAN_6x1_PH128_K35",   6, 1, 35, 1, true,  true,  false, 106},
        {"SCAN_6x1_SEL_PH128",   6, 1, 16, 1, true,  true,  true,  107},
        // TP3 Rank 1: (4, 2) — gqa=2, 6 inactive head slots per CTA + kh=1 traps `kh*8`!
        {"SCAN_4x2_SPLIT_K7",    4, 2,  7, 2, false, false, false, 201},
        {"SCAN_4x2_SPLIT_K35",   4, 2, 35, 2, false, false, false, 202},
        {"SCAN_4x2_DIR_K1",      4, 2,  1, 1, true,  false, false, 203},
        {"SCAN_4x2_DIR_K16",     4, 2, 16, 1, true,  false, false, 204},
        {"SCAN_4x2_PH128_K7",    4, 2,  7, 1, true,  true,  false, 205},
        {"SCAN_4x2_PH128_K35",   4, 2, 35, 1, true,  true,  false, 206},
        {"SCAN_4x2_SEL_DIR",     4, 2, 16, 1, true,  false, true,  207},
        // TP2 / full-width regressions: (8, 1) and (16, 2)
        {"SCAN_8x1_SPLIT_K16",   8, 1, 16, 2, false, false, false, 301},
        {"SCAN_8x1_PH128_K17",   8, 1, 17, 1, true,  true,  false, 302},
        {"SCAN_16x2_DIR_K9",    16, 2,  9, 1, true,  false, false, 303},
    };
    for (const auto& c : scan_cases) {
        if (!test_scan_case(c.tag, c.h, c.kv, c.nk, c.sp, c.d1, c.ph, c.sel, c.seed)) return 1;
    }

    struct Direct1Row { const char* tag; int h; int kv; int nk; bool ph; uint32_t seed; };
    const Direct1Row d1_cases[] = {
        {"D1_6x1_OUT_K1",    6, 1,  1, false, 401},
        {"D1_6x1_PH128_K35", 6, 1, 35, true,  402},
        {"D1_4x2_OUT_K7",    4, 2,  7, false, 403},
        {"D1_4x2_PH128_K16", 4, 2, 16, true,  404},
        {"D1_4x2_OUT_K35",   4, 2, 35, false, 405},
        {"D1_8x1_PH128_K17", 8, 1, 17, true,  406},
    };
    for (const auto& c : d1_cases) {
        if (!test_direct1_case(c.tag, c.h, c.kv, c.nk, c.ph, c.seed)) return 2;
    }

    std::printf("QSA_128T_SIM_ALL_PASS\n");
    return 0;
}
"""


def run_r1_qsa_128t_live_sim(qsa_src: str) -> List[Finding]:
    hip_dev, errs = preprocess_mode(qsa_src, "HIP_DEVICE")
    if errs:
        return [Finding("R1_SIM_PP_ERR", "; ".join(errs))]
    scan_fn = extract_function_def(hip_dev, "ov_fp16_scan_core")
    d1_fn = extract_function_def(hip_dev, "ov_fp16_qhead_direct1_core")
    if not scan_fn or not d1_fn:
        return [Finding("R1_SIM_EXTRACT_MISSING", "ov_fp16_scan_core or ov_fp16_qhead_direct1_core missing")]
    code = (
        QSA_128T_SIM_TMPL
        .replace("__SCAN_CORE_FN__", scan_fn)
        .replace("__DIRECT1_CORE_FN__", d1_fn)
    )
    rc, out, err = compile_and_run_cpp20(code, "qsa_128t_sim", timeout=45)
    if rc == -200:
        return [Finding("R1_SIM_TIMEOUT_DEADLOCK", err)]
    if rc != 0 or "QSA_128T_SIM_ALL_PASS" not in out:
        return [Finding("R1_SIM_EXEC_FAIL", f"rc={rc}\nout={out[-1500:]}\nerr={err[-1500:]}")]
    return []


# ---------------------------------------------------------------------------
# R2 Auditors & Live Router Mod-3 Truth Table + Wave32 Top-8 Simulation
# ---------------------------------------------------------------------------

ROUTER_SIM_TMPL = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define __device__
#define __host__
#define __forceinline__ inline

__OWNED_HELPER_FN__

static inline uint32_t imma_route_float_to_sortable_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float imma_route_sortable_u32_to_float(uint32_t s) {
    const uint32_t mask = (s & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const uint32_t u = s ^ mask;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

// Simulates the exact wave32 Top-8 + softmax + parity_rank filter epilogue extracted from imma_repack.hip
static void run_wave32_route_row(const float* logits, int n_expert, int parity_rank,
                                 int32_t out_ids[8], float out_wts[8]) {
    uint64_t keys[32][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        for (int s = 0; s < 8; ++s) {
            const int id = lane + s * 32;
            if (id < n_expert) {
                keys[lane][s] = (uint64_t(imma_route_float_to_sortable_u32(logits[id])) << 32) | uint32_t(255 - id);
            } else {
                keys[lane][s] = 0ULL;
            }
        }
    }
    int32_t top_id[8] = {};
    float top_v[8] = {};
    for (int j = 0; j < 8; ++j) {
        uint64_t best = 0ULL;
        for (int lane = 0; lane < 32; ++lane) {
            for (int s = 0; s < 8; ++s) {
                if (keys[lane][s] > best) best = keys[lane][s];
            }
        }
        const uint32_t b_hi = uint32_t(best >> 32);
        const uint32_t b_lo = uint32_t(best & 0xFFFFFFFFu);
        const int win_id = 255 - int(b_lo & 0xFFu);
        const float win_v = ((b_hi | b_lo) != 0u) ? imma_route_sortable_u32_to_float(b_hi) : -3.4e38f;
        top_id[j] = win_id;
        top_v[j] = win_v;
        keys[win_id & 31][win_id >> 5] = 0ULL;
    }
    float ev[8] = {};
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        ev[j] = std::exp(top_v[j] - top_v[0]);
        sum += ev[j];
    }
    const float denom = std::fmax(sum, 6.103515625e-5f);
    for (int j = 0; j < 8; ++j) {
        int32_t out_id = top_id[j];
        float out_w = ev[j] / denom;
        if (!imma_expert_owned_by_rank(out_id, parity_rank)) {
            out_id = -1;
            out_w = 0.0f;
        }
        out_ids[j] = out_id;
        out_wts[j] = out_w;
    }
}

int main() {
    // 1. Exhaustive 256-expert truth table across parity_rank in {-1, 0, 1, 48, 49, 50, 64..67}
    int cnt_all = 0;
    for (int e = 0; e < 256; ++e) {
        if (!imma_expert_owned_by_rank(e, -1)) {
            std::printf("TRUTH_FAIL pr=-1 eid=%d\n", e);
            return 1;
        }
        ++cnt_all;
    }
    if (cnt_all != 256) return 1;

    // TP2 backward compatibility: 0, 1
    int tp2_cnt[2] = {0, 0};
    for (int e = 0; e < 256; ++e) {
        const bool o0 = imma_expert_owned_by_rank(e, 0);
        const bool o1 = imma_expert_owned_by_rank(e, 1);
        if (o0 != ((e & 1) == 0) || o1 != ((e & 1) == 1) || (o0 == o1)) {
            std::printf("TRUTH_TP2_FAIL eid=%d o0=%d o1=%d\n", e, int(o0), int(o1));
            return 2;
        }
        tp2_cnt[0] += int(o0);
        tp2_cnt[1] += int(o1);
    }
    if (tp2_cnt[0] != 128 || tp2_cnt[1] != 128) {
        std::printf("TRUTH_TP2_CNT_FAIL %d %d\n", tp2_cnt[0], tp2_cnt[1]);
        return 2;
    }

    // TP3 exact mod-3 disjoint complete partition: 48=(3<<4)|0, 49=(3<<4)|1, 50=(3<<4)|2
    int tp3_cnt[3] = {0, 0, 0};
    for (int e = 0; e < 256; ++e) {
        const bool o0 = imma_expert_owned_by_rank(e, 48);
        const bool o1 = imma_expert_owned_by_rank(e, 49);
        const bool o2 = imma_expert_owned_by_rank(e, 50);
        const int owners = int(o0) + int(o1) + int(o2);
        if (owners != 1 || o0 != ((e % 3) == 0) || o1 != ((e % 3) == 1) || o2 != ((e % 3) == 2)) {
            std::printf("TRUTH_TP3_FAIL eid=%d o=(%d,%d,%d)\n", e, int(o0), int(o1), int(o2));
            return 3;
        }
        tp3_cnt[0] += int(o0);
        tp3_cnt[1] += int(o1);
        tp3_cnt[2] += int(o2);
    }
    if (tp3_cnt[0] != 86 || tp3_cnt[1] != 85 || tp3_cnt[2] != 85) {
        std::printf("TRUTH_TP3_CNT_FAIL %d %d %d\n", tp3_cnt[0], tp3_cnt[1], tp3_cnt[2]);
        return 3;
    }

    // World=4 forward generalization: 64..67
    int tp4_cnt[4] = {0, 0, 0, 0};
    for (int e = 0; e < 256; ++e) {
        int owners = 0;
        for (int r = 0; r < 4; ++r) {
            const bool o = imma_expert_owned_by_rank(e, (4 << 4) | r);
            if (o != ((e % 4) == r)) {
                std::printf("TRUTH_TP4_FAIL eid=%d r=%d\n", e, r);
                return 4;
            }
            owners += int(o);
            tp4_cnt[r] += int(o);
        }
        if (owners != 1) return 4;
    }
    for (int r = 0; r < 4; ++r) if (tp4_cnt[r] != 64) return 4;

    // 2. Softmax-before-filter 0-ULP partition invariance across TP3 ranks (including ties & -0.0f)
    float logits[256];
    uint32_t rng = 0x51A7BEEFu;
    for (int i = 0; i < 256; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        logits[i] = -3.0f + 6.0f * float(rng & 0xFFFFu) / 65535.0f;
    }
    // Force exact tie between experts 3 (mod3=0), 4 (mod3=1), 5 (mod3=2) and -0.0f
    logits[3] = 9.5f; logits[4] = 9.5f; logits[5] = 9.5f; logits[6] = -0.0f;

    int32_t ref_id[8], id0[8], id1[8], id2[8];
    float ref_w[8], w0[8], w1[8], w2[8];
    run_wave32_route_row(logits, 256, -1, ref_id, ref_w);
    run_wave32_route_row(logits, 256, 48, id0, w0);
    run_wave32_route_row(logits, 256, 49, id1, w1);
    run_wave32_route_row(logits, 256, 50, id2, w2);

    // Tie-break must preserve smaller expert IDs first: 3, 4, 5
    if (ref_id[0] != 3 || ref_id[1] != 4 || ref_id[2] != 5) {
        std::printf("TIE_FAIL got=%d,%d,%d\n", ref_id[0], ref_id[1], ref_id[2]);
        return 5;
    }
    for (int j = 0; j < 8; ++j) {
        int active = 0;
        int32_t kept = -1;
        float kept_w = 0.0f;
        const int32_t ids[3] = {id0[j], id1[j], id2[j]};
        const float wts[3] = {w0[j], w1[j], w2[j]};
        for (int r = 0; r < 3; ++r) {
            if (ids[r] >= 0) {
                ++active;
                kept = ids[r];
                kept_w = wts[r];
            } else if (wts[r] != 0.0f) {
                std::printf("FILTER_NONZERO_W j=%d r=%d w=%g\n", j, r, wts[r]);
                return 6;
            }
        }
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &kept_w, 4);
        std::memcpy(&bb, &ref_w[j], 4);
        if (active != 1 || kept != ref_id[j] || ba != bb) {
            std::printf("SUM_INVARIANCE_FAIL j=%d active=%d kept=%d ref=%d\n", j, active, kept, ref_id[j]);
            return 7;
        }
    }

    std::printf("ROUTER_MOD3_ALL_PASS\n");
    return 0;
}
"""


def audit_r2_router_mod3(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs_h = preprocess_mode(repack_src, "HIP_DEVICE")
    musa_dev, errs_m = preprocess_mode(repack_src, "MUSA_DEVICE")
    if errs_h or errs_m:
        return [Finding("R2_REPACK_PP_ERR", f"hip={errs_h} musa={errs_m}")]

    # 1. Helper must exist in HIP_DEVICE
    helper_fn = extract_function_def(hip_dev, "imma_expert_owned_by_rank")
    if not helper_fn:
        findings.append(
            Finding("R2_OWNED_HELPER_MISSING", "imma_expert_owned_by_rank(eid, parity_rank) missing in imma_repack.hip")
        )

    # 2. Zero hardcoded `(& 1) != parity_rank` residuals anywhere in HIP_DEVICE or MUSA_DEVICE kernels
    for mname, view in (("HIP_DEVICE", hip_dev), ("MUSA_DEVICE", musa_dev)):
        for kname, kbody in extract_all_functions_mentioning(view, "parity_rank"):
            if re.search(r"\(\s*(?:out_id|eid|my_id|raw_eid)\s*&\s*1\s*\)\s*!=\s*parity_rank", kbody):
                findings.append(
                    Finding(
                        "R2_HARDCODED_BITAND1_LEAK",
                        f"{mname}::{kname} still hardcodes `(id & 1) != parity_rank` instead of imma_expert_owned_by_rank()",
                    )
                )
            if mname == "HIP_DEVICE" and "d_ids_out" in kbody and "imma_expert_owned_by_rank" not in kbody:
                findings.append(
                    Finding(
                        "R2_KERNEL_NOT_CALLING_OWNED_HELPER",
                        f"{mname}::{kname} writes d_ids_out with parity_rank but never calls imma_expert_owned_by_rank()",
                    )
                )

    # 3. Live C++20 exhaustive 256-expert truth table + Wave32 Top-8 simulation
    if helper_fn:
        code = ROUTER_SIM_TMPL.replace("__OWNED_HELPER_FN__", helper_fn)
        rc, out, err = compile_and_run_cpp20(code, "router_mod3_sim")
        if rc != 0 or "ROUTER_MOD3_ALL_PASS" not in out:
            findings.append(Finding("R2_LIVE_MOD3_SIM_FAIL", f"rc={rc}\nout={out}\nerr={err}"))

    return findings


# ---------------------------------------------------------------------------
# R3 Auditors: PerHead128 n_in Relax (Dispatch + 128T 0-ULP Sim) & seams_qwen4.cpp
# ---------------------------------------------------------------------------

PH128_DISPATCH_HARNESS_TMPL = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct uint4 { uint32_t x, y, z, w; };
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
using cudaStream_t = void*;

struct ImmaU4DenseMeta {
    void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t smooth_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    int asym_group = 0;
    bool is_u3 = false;
};

struct ImmaPerHead128X {
    const uint32_t* x_u32 = nullptr;
    const float* h_scale = nullptr;
    const int32_t* h_bias = nullptr;
    int n_in = 0;
    int rows = 0;
};

static inline bool imma_u4_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= 32768 && (n_in % 256) == 0 && n_out >= 64 && (n_out % 64) == 0;
}

static inline bool imma_musa_gdn_wo_ph128_r2_enabled() noexcept { return false; }
static inline bool imma_musa_gdn_wo_ph128_r3_enabled() noexcept { return false; }
static inline bool imma_musa_wo_perhead128_imma_enabled() noexcept { return false; }
static inline bool imma_musa_wo_slc_direct_enabled() noexcept { return false; }

struct LaunchRec {
    std::string kind;
    int r_tmpl;
    unsigned gx, gy, bx;
    int n_in;
};
static std::vector<LaunchRec> g_launches;

template <int THREADS, int R, int SX_STRIDE>
static void record_fw_ph128(dim3 g, dim3 b, int n_in) {
    g_launches.push_back({"fw", R, g.x, g.y, b.x, n_in});
}

template <int R>
static void record_256cta_ph128(unsigned gx, unsigned bx, int n_in) {
    g_launches.push_back({"256cta", R, gx, 1u, bx, n_in});
}

template <int R>
static void record_256cta_slc_ph128(unsigned gx, unsigned bx, int n_in) {
    g_launches.push_back({"256cta_slc", R, gx, 1u, bx, n_in});
}

template <int R>
static void record_souter_imma_ph128(unsigned gx, unsigned bx, int n_in) {
    g_launches.push_back({"souter_imma", R, gx, 1u, bx, n_in});
}

__DISPATCH_FN__

struct Case {
    const char* name;
    int w_nin;
    int px_nin;
    int n_out;
    int rows;
    bool expect_ok;
    const char* expect_kind;
    int expect_r;
};

int main() {
    uint8_t dummy_w[64] = {};
    uint32_t dummy_x[16] = {};
    float dummy_sc[16] = {};
    int32_t dummy_bi[16] = {};
    float dummy_y[16] = {};
    void* fake_st = (void*)0x1234;

    const Case cases[] = {
        __CASE_ROWS__
    };
    int fails = 0;
    for (const auto& c : cases) {
        g_launches.clear();
        ImmaU4DenseMeta w{};
        w.base = dummy_w;
        w.n_in = c.w_nin;
        w.n_out = c.n_out;
        w.n_out_padded = ((c.n_out + 63) / 64) * 64;
        ImmaPerHead128X px{dummy_x, dummy_sc, dummy_bi, c.px_nin, c.rows};
        const bool ok = imma_u4_dense_decode_perhead128(w, px, dummy_y, fake_st, 1.0f);
        if (ok != c.expect_ok) {
            std::printf("PH128_DISP_FAIL[%s] n_in=%d rows=%d got_ok=%d expect_ok=%d\n",
                        c.name, c.w_nin, c.rows, int(ok), int(c.expect_ok));
            ++fails;
            continue;
        }
        if (!c.expect_ok) {
            if (!g_launches.empty()) {
                std::printf("PH128_DISP_SPURIOUS_LAUNCH[%s] count=%zu\n", c.name, g_launches.size());
                ++fails;
            }
            continue;
        }
        if (g_launches.size() != 1u || g_launches[0].kind != c.expect_kind || g_launches[0].r_tmpl != c.expect_r) {
            std::printf("PH128_DISP_ROUTE_FAIL[%s] n=%zu kind=%s r=%d expect=(%s,%d)\n",
                        c.name, g_launches.size(),
                        g_launches.empty() ? "none" : g_launches[0].kind.c_str(),
                        g_launches.empty() ? -1 : g_launches[0].r_tmpl,
                        c.expect_kind, c.expect_r);
            ++fails;
        }
        if (std::string(c.expect_kind) == "fw" && g_launches[0].gy != 1u) {
            std::printf("PH128_DISP_GY_FAIL[%s] gy=%u != 1\n", c.name, g_launches[0].gy);
            ++fails;
        }
    }
    if (fails == 0) std::printf("PH128_DISPATCH_ALL_PASS\n");
    return fails ? 1 : 0;
}
"""


def _rewrite_ph128_launches_for_host_test(fn_src: str) -> str:
    """Replace <<<...>>> launches inside imma_u4_dense_decode_perhead128 with recorder calls."""
    out = fn_src
    # Replace fw_perhead128_rN_kernel<128, R, 512><<<grid, 128, 0, st>>>(...);
    out = re.sub(
        r"imma_u4_c64_fw_perhead128_rN_kernel\s*<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,>]+)(?:,[^>]*)?>>>\s*\([^;]*\)\s*;",
        r"record_fw_ph128<\1, \2, \3>(\4, dim3(\5), w.n_in);",
        out,
        flags=re.S,
    )
    # Replace 256cta_rN_kernel<R><<<blocks8, 256, 0, st>>>(...);
    out = re.sub(
        r"imma_u4_c64_perhead128_256cta_rN_kernel\s*<\s*(\d+)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,>]+)(?:,[^>]*)?>>>\s*\([^;]*\)\s*;",
        r"record_256cta_ph128<\1>(\2, \3, w.n_in);",
        out,
        flags=re.S,
    )
    # Replace 256cta_slc_rN_kernel<R><<<blocks8, 256, 0, st>>>(...);
    out = re.sub(
        r"imma_u4_c64_perhead128_256cta_slc_rN_kernel\s*<\s*(\d+)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,>]+)(?:,[^>]*)?>>>\s*\([^;]*\)\s*;",
        r"record_256cta_slc_ph128<\1>(\2, \3, w.n_in);",
        out,
        flags=re.S,
    )
    # Replace souter_imma_n8_kernel<R><<<blocks16, 128, 0, st>>>(...);
    out = re.sub(
        r"imma_u4_c64_perhead128_souter_imma_n8_kernel\s*<\s*(\d+)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,>]+)(?:,[^>]*)?>>>\s*\([^;]*\)\s*;",
        r"record_souter_imma_ph128<\1>(\2, \3, w.n_in);",
        out,
        flags=re.S,
    )
    return out


PH128_128T_SIM_TMPL = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static

struct uint4 { uint32_t x, y, z, w; };
struct dim3_sim { unsigned x, y, z; };

struct Cta128 {
    std::barrier<> blk_bar{128};
    std::barrier<> wave_bar[4] = {std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
    float shfl_f32[4][32] = {};
};

static thread_local Cta128* g_cta = nullptr;
static thread_local dim3_sim threadIdx = {0, 0, 0};
static thread_local dim3_sim blockIdx = {0, 0, 0};

static inline void __syncthreads() { g_cta->blk_bar.arrive_and_wait(); }
static inline void __builtin_amdgcn_sched_barrier(int) {}

static inline float __shfl_xor(float v, int mask, int = 32) {
    const int w = int(threadIdx.x) >> 5;
    const int l = int(threadIdx.x) & 31;
    g_cta->shfl_f32[w][l] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    const float r = g_cta->shfl_f32[w][l ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return acc;
}

// ---- Verbatim extracted kernel ----
__KERNEL_FN__
// ---- End extracted kernel ----

static void pack_u4_c64(const std::vector<uint8_t>& qw, int n_in, int n_pad, std::vector<uint4>& w_u4) {
    const int k128 = n_in >> 7;
    const int nb64 = n_pad / 64;
    w_u4.assign(size_t(nb64) * size_t(k128) * 256u, uint4{0, 0, 0, 0});
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int row64 = 0; row64 < 64; ++row64) {
                const int row = b64 * 64 + row64;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int lane = row64 * 4 + k4;
                    uint32_t words[4] = {0, 0, 0, 0};
                    for (int wi = 0; wi < 4; ++wi) {
                        const int off = wi * 8;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {
                            const int col_lo = kt * 128 + (off + k4) * 4 + b;
                            const int col_hi = kt * 128 + (off + 4 + k4) * 4 + b;
                            const uint32_t lo = uint32_t(qw[size_t(row) * size_t(n_in) + size_t(col_lo)] & 0xFu);
                            const uint32_t hi = uint32_t(qw[size_t(row) * size_t(n_in) + size_t(col_hi)] & 0xFu);
                            ww |= ((lo | (hi << 4)) << (8 * b));
                        }
                        words[wi] = ww;
                    }
                    w_u4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(lane)] =
                        uint4{words[0], words[1], words[2], words[3]};
                }
            }
        }
    }
}

static uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

template <int R>
static bool run_case(const char* tag, int n_in, int n_out, int rows, float out_scale, uint32_t seed) {
    const int n_pad = ((n_out + 63) / 64) * 64;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    uint32_t rng = seed;

    std::vector<uint8_t> qw(size_t(n_pad) * size_t(n_in));
    for (size_t i = 0; i < qw.size(); ++i) qw[i] = uint8_t(xorshift32(rng) & 15u);
    std::vector<uint4> w_u4;
    pack_u4_c64(qw, n_in, n_pad, w_u4);

    auto w_scales = std::make_unique<float[]>(size_t(n_out));
    for (int j = 0; j < n_out; ++j) w_scales[size_t(j)] = 0.05f + 0.3f * float(xorshift32(rng) & 255u) / 255.0f;

    // Tight heap allocations for x_u32, h_scale, h_bias to catch ANY OOB under ASan!
    std::vector<uint8_t> qx(size_t(rows) * size_t(n_in));
    auto x_u32 = std::make_unique<uint32_t[]>(size_t(rows) * size_t(k_u32));
    auto h_scale = std::make_unique<float[]>(size_t(rows) * size_t(k128));
    auto h_bias = std::make_unique<int32_t[]>(size_t(rows) * size_t(k128));

    for (int r = 0; r < rows; ++r) {
        for (int kt = 0; kt < k128; ++kt) {
            uint32_t hsum = 0u;
            const bool hi_bias = ((r + kt) & 1) == 0;
            for (int c = 0; c < 128; ++c) {
                // Strong non-zero bias to catch h_bias scaling errors
                const uint8_t v = hi_bias ? uint8_t(210 + (xorshift32(rng) % 45))
                                          : uint8_t(1 + (xorshift32(rng) % 45));
                qx[size_t(r) * size_t(n_in) + size_t(kt * 128 + c)] = v;
                hsum += v;
            }
            for (int w = 0; w < 32; ++w) {
                const size_t base = size_t(r) * size_t(n_in) + size_t(kt * 128 + w * 4);
                x_u32[size_t(r) * size_t(k_u32) + size_t(kt * 32 + w)] =
                    uint32_t(qx[base]) | (uint32_t(qx[base + 1]) << 8) |
                    (uint32_t(qx[base + 2]) << 16) | (uint32_t(qx[base + 3]) << 24);
            }
            h_scale[size_t(r) * size_t(k128) + size_t(kt)] =
                0.02f + 0.4f * float(xorshift32(rng) & 255u) / 255.0f;
            h_bias[size_t(r) * size_t(k128) + size_t(kt)] = int32_t(131072u - (hsum << 3));
        }
    }

    // Exact tight output buffer surrounded by front/back canaries (inside same tight alloc check + tail guard)
    const size_t y_len = size_t(rows) * size_t(n_out);
    auto y = std::make_unique<float[]>(y_len);
    std::fill_n(y.get(), y_len, -54321.0f);

    // Execute boundary CTAs: first CTA (0), middle CTA, and last CTA (n_pad/32 - 1, covers non-32-aligned tail!)
    const int n_ctas = n_pad / 32;
    const int test_ctas[3] = {0, n_ctas / 2, n_ctas - 1};
    for (int ci = 0; ci < 3; ++ci) {
        const int bx = test_ctas[ci];
        Cta128 cta;
        std::vector<std::thread> ths;
        ths.reserve(128);
        for (int t = 0; t < 128; ++t) {
            ths.emplace_back([&, t]() {
                g_cta = &cta;
                blockIdx = {unsigned(bx), 0, 0};
                threadIdx = {unsigned(t), 0, 0};
                imma_u4_c64_fw_perhead128_rN_kernel<128, R, 512>(
                    w_u4.data(), w_scales.get(), x_u32.get(), h_scale.get(), h_bias.get(),
                    y.get(), n_in, n_out, rows, out_scale);
            });
        }
        for (auto& th : ths) th.join();

        // Exact 0-ULP verification matching exact FP32 accumulation order per k128 tile
        const int col_beg = bx * 32;
        const int col_end = std::min(n_out, col_beg + 32);
        for (int r = 0; r < rows; ++r) {
            for (int col = col_beg; col < col_end; ++col) {
                float acc = 0.0f;
                for (int kt = 0; kt < k128; ++kt) {
                    int32_t dot_signed = 0;
                    for (int c = 0; c < 128; ++c) {
                        const int32_t wv = int32_t(qw[size_t(col) * size_t(n_in) + size_t(kt * 128 + c)]) - 8;
                        const int32_t xv = int32_t(qx[size_t(r) * size_t(n_in) + size_t(kt * 128 + c)]) - 128;
                        dot_signed += wv * xv;
                    }
                    acc = fmaf(float(dot_signed), h_scale[size_t(r) * size_t(k128) + size_t(kt)], acc);
                }
                // Note: kernel computes fmaf across 4 lanes then shfl-adds the 4 partial floats.
                // Check exact floating-point sum of the 4 k4-lane accumulators for strict 0-ULP!
                float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int kt = 0; kt < k128; ++kt) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint32_t dv = 0u, wsu = 0u;
                        for (int wi = 0; wi < 4; ++wi) {
                            const int off = wi * 8;
                            for (int b = 0; b < 4; ++b) {
                                const int col_lo = kt * 128 + (off + k4) * 4 + b;
                                const int col_hi = kt * 128 + (off + 4 + k4) * 4 + b;
                                const uint32_t wlo = qw[size_t(col) * size_t(n_in) + size_t(col_lo)];
                                const uint32_t whi = qw[size_t(col) * size_t(n_in) + size_t(col_hi)];
                                const uint32_t xlo = qx[size_t(r) * size_t(n_in) + size_t(col_lo)];
                                const uint32_t xhi = qx[size_t(r) * size_t(n_in) + size_t(col_hi)];
                                dv += wlo * xlo + whi * xhi;
                                wsu += wlo + whi;
                            }
                        }
                        const int32_t hb = (k4 == 0) ? h_bias[size_t(r) * size_t(k128) + size_t(kt)] : 0;
                        const int32_t adj = int32_t(dv - (wsu << 7)) + hb;
                        lane_acc[k4] = fmaf(float(adj), h_scale[size_t(r) * size_t(k128) + size_t(kt)], lane_acc[k4]);
                    }
                }
                const float ref = ((lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3])) *
                                  (w_scales[size_t(col)] * out_scale);
                const float got = y[size_t(r) * size_t(n_out) + size_t(col)];
                uint32_t bg = 0, br = 0;
                std::memcpy(&bg, &got, 4);
                std::memcpy(&br, &ref, 4);
                if (bg != br) {
                    std::printf("PH128_0ULP_FAIL[%s] r=%d col=%d got=%.8g ref=%.8g (exact=%.8g)\n",
                                tag, r, col, got, ref, acc * w_scales[size_t(col)] * out_scale);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    if (!run_case<4>("TP3_NIN1024_R3_NON32", 1024, 1053, 3, 1.25f, 11)) return 1;
    if (!run_case<4>("TP3_NIN1280_R4_EXACT", 1280, 1024, 4, 0.75f, 22)) return 2;
    if (!run_case<4>("TP3_NIN1536_R3_TAIL",  1536, 1085, 3, -0.5f, 33)) return 3;
    if (!run_case<8>("TP3_NIN1024_R7_NON32", 1024, 1053, 7, 1.0f,  44)) return 4;
    if (!run_case<8>("TP3_NIN1280_R8_EXACT", 1280, 1088, 8, 0.85f, 55)) return 5;
    if (!run_case<8>("TP3_NIN1536_R5_TAIL",  1536, 1029, 5, 1.5f,  66)) return 6;
    std::printf("PH128_128T_0ULP_ALL_PASS\n");
    return 0;
}
"""


def audit_r3_perhead128_and_seams_qwen4(u4_src: str, seams_q4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    # --- Part A: imma_u4_experts.hip dispatch gate (HIP + MUSA) ---
    hip_host, err_hh = preprocess_mode(u4_src, "HIP_CXX_HOST")
    musa_host, err_mh = preprocess_mode(u4_src, "MUSA_CXX_HOST")
    hip_dev, err_hd = preprocess_mode(u4_src, "HIP_DEVICE")
    if err_hh or err_mh or err_hd:
        return [Finding("R3_U4_PP_ERR", f"hh={err_hh} mh={err_mh} hd={err_hd}")]

    fn_disp_hip = extract_function_def(hip_host, "imma_u4_dense_decode_perhead128")
    fn_disp_musa = extract_function_def(musa_host, "imma_u4_dense_decode_perhead128")
    if not fn_disp_hip or not fn_disp_musa:
        findings.append(Finding("R3_PH128_DISP_MISSING", "imma_u4_dense_decode_perhead128 missing"))
    else:
        hip_cases = "\n".join([
            '{"HIP_1024_R1",  1024, 1024, 2048,  1, true,  "fw", 4},',
            '{"HIP_1024_R4",  1024, 1024, 2048,  4, true,  "fw", 4},',
            '{"HIP_1280_R4",  1280, 1280, 2048,  4, true,  "fw", 4},',
            '{"HIP_1280_R8",  1280, 1280, 2048,  8, true,  "fw", 8},',
            '{"HIP_1280_R16", 1280, 1280, 2048, 16, true,  "fw", 16},',
            '{"HIP_1536_R3",  1536, 1536, 2048,  3, true,  "fw", 4},',
            '{"HIP_1536_R9",  1536, 1536, 2048,  9, true,  "fw", 16},',
            '{"HIP_2048_R16", 2048, 2048, 2048, 16, true,  "fw", 16},',
            '{"HIP_4096_R4",  4096, 4096, 2048,  4, true,  "256cta", 4},',
            '{"HIP_4096_R8",  4096, 4096, 2048,  8, true,  "256cta", 8},',
            '{"HIP_4096_R9",  4096, 4096, 2048,  9, false, "", 0},',
            # Adversarial invalid n_in set (including 2304 which would silently truncate in 256cta!)
            '{"HIP_BAD_512",   512,  512, 2048,  4, false, "", 0},',
            '{"HIP_BAD_768",   768,  768, 2048,  4, false, "", 0},',
            '{"HIP_BAD_1152", 1152, 1152, 2048,  4, false, "", 0},',
            '{"HIP_BAD_2304", 2304, 2304, 2048,  2, false, "", 0},',
            '{"HIP_BAD_4352", 4352, 4352, 2048,  4, false, "", 0},',
            '{"HIP_BAD_MISM", 1280, 1536, 2048,  4, false, "", 0},',
            '{"HIP_BAD_R0",   1280, 1280, 2048,  0, false, "", 0},',
            '{"HIP_BAD_R17",  1280, 1280, 2048, 17, false, "", 0},',
        ])
        code_h = (
            PH128_DISPATCH_HARNESS_TMPL
            .replace("__DISPATCH_FN__", _rewrite_ph128_launches_for_host_test(fn_disp_hip))
            .replace("__CASE_ROWS__", hip_cases)
        )
        rc, out, err = compile_and_run_cpp20(code_h, "ph128_disp_hip")
        if rc != 0 or "PH128_DISPATCH_ALL_PASS" not in out:
            findings.append(Finding("R3_PH128_HIP_DISPATCH_FAIL", f"rc={rc}\nout={out}\nerr={err}"))

        musa_cases = "\n".join([
            '{"MUSA_2048_R4", 2048, 2048, 2048, 4, true,  "256cta", 4},',
            '{"MUSA_4096_R8", 4096, 4096, 2048, 8, true,  "256cta", 8},',
            '{"MUSA_2048_R9", 2048, 2048, 2048, 9, true,  "256cta", 16},',
            '{"MUSA_BAD_R17", 2048, 2048, 2048,17, false, "", 0},',
            '{"MUSA_BAD_1280",1280, 1280, 2048, 2, false, "", 0},',
        ])
        code_m = (
            PH128_DISPATCH_HARNESS_TMPL
            .replace("__DISPATCH_FN__", _rewrite_ph128_launches_for_host_test(fn_disp_musa))
            .replace("__CASE_ROWS__", musa_cases)
        )
        rc, out, err = compile_and_run_cpp20(code_m, "ph128_disp_musa")
        if rc != 0 or "PH128_DISPATCH_ALL_PASS" not in out:
            findings.append(Finding("R3_PH128_MUSA_DISPATCH_FAIL", f"rc={rc}\nout={out}\nerr={err}"))

    # --- Part B: Live 128T ASan+UBSan 0-ULP kernel sim for n_in in {1024, 1280, 1536} ---
    k_ph128 = extract_function_def(hip_dev, "imma_u4_c64_fw_perhead128_rN_kernel")
    if not k_ph128:
        findings.append(Finding("R3_PH128_KERNEL_MISSING", "imma_u4_c64_fw_perhead128_rN_kernel missing in HIP_DEVICE"))
    else:
        k_clean = strip_balanced_macro_call(k_ph128, "__launch_bounds__")
        code_sim = PH128_128T_SIM_TMPL.replace("__KERNEL_FN__", k_clean)
        rc, out, err = compile_and_run_cpp20(code_sim, "ph128_128t_sim", timeout=45)
        if rc != 0 or "PH128_128T_0ULP_ALL_PASS" not in out:
            findings.append(Finding("R3_PH128_128T_SIM_FAIL", f"rc={rc}\nout={out[-1500:]}\nerr={err[-1500:]}"))

    # --- Part C: leapquant-v3/src/seams_qwen4.cpp single-seq GDN use_ph128 unlock ---
    sq4_hip, err_sh = preprocess_mode(seams_q4_src, "HIP_CXX_HOST")
    sq4_musa, err_sm = preprocess_mode(seams_q4_src, "MUSA_CXX_HOST")
    if err_sh or err_sm:
        findings.append(Finding("R3_SEAMS_Q4_PP_ERR", f"hip={err_sh} musa={err_sm}"))
        return findings

    # Locate single-seq `if (fused_ok)` block surrounding leap_q4_gdn_raw_fp16_state_only_r1/rN
    m_r1 = re.search(r"leap_q4_gdn_raw_fp16_state_only_r1\s*\(", sq4_hip)
    if not m_r1:
        findings.append(Finding("R3_SEAMS_Q4_SINGLE_SEQ_MISSING", "leap_q4_gdn_raw_fp16_state_only_r1 missing in HIP_CXX_HOST"))
        return findings
    blk_start = sq4_hip.rfind("if (fused_ok)", 0, m_r1.start())
    if blk_start < 0:
        findings.append(Finding("R3_SEAMS_Q4_FUSED_OK_MISSING", "single-seq `if (fused_ok)` block not found in HIP_CXX_HOST"))
        return findings
    ob = sq4_hip.find("{", blk_start)
    cb = find_balanced(sq4_hip, ob, "{", "}")
    if cb < 0:
        findings.append(Finding("R3_SEAMS_Q4_UNBALANCED", "unbalanced `if (fused_ok)` block"))
        return findings
    single_blk = sq4_hip[ob:cb + 1]

    if re.search(r"\bconst\s+bool\s+use_ph128\s*=\s*false\s*;", single_blk):
        findings.append(
            Finding(
                "R3_SEAMS_Q4_HIP_USE_PH128_HARDCODED_FALSE",
                "seams_qwen4.cpp [HIP] single-seq GDN still hardcodes `const bool use_ph128 = false;`",
            )
        )
    if re.search(r"\bq4_ph128_decide\s*\(", single_blk):
        decide_fn = extract_function_def(sq4_hip, "q4_ph128_decide") or ""
        if not re.search(r"resolve_can_perhead128_wo\s*\(\s*\)", decide_fn):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_CAN_PH128", "seams_qwen4.cpp [HIP] q4_ph128_decide missing resolve_can_perhead128_wo()"))
        if not re.search(r"can_ph128\s*\(\s*b\.wo\.p\s*,", decide_fn):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_CAN_CALL", "seams_qwen4.cpp [HIP] q4_ph128_decide missing can_ph128(b.wo.p, ...) gate"))
        if not re.search(r"q4_ph128_decide\s*\([\s\S]{0,220}?raw_wo_q8\s*==\s*nullptr", single_blk) or not re.search(r"q4_ph128_decide\s*\([\s\S]{0,220}?,\s*16\s*\)", single_blk):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_CAN_CALL", "seams_qwen4.cpp [HIP] single-seq q4_ph128_decide missing raw_wo_q8==nullptr or max_rows=16"))
        if not re.search(r"\bph128\.arm\s*\(\s*e->gated_\s*,\s*e->q8_\s*,", single_blk) or not re.search(r"resolve_arm_pending_perhead128\s*\(\s*\)", decide_fn):
            findings.append(
                Finding(
                    "R3_SEAMS_Q4_HIP_MISSING_ARM_PH128",
                    "seams_qwen4.cpp [HIP] single-seq GDN unlocked use_ph128 without ph128.arm(e->gated_, e->q8_, ...) -> garbage wo input!",
                )
            )
        if not re.search(r"e->v_heads_\s*\*\s*e->s_dim_\s*!=\s*int\s*\(\s*b\.wo\.n_in\s*\)", decide_fn):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_DIM_GUARD", "seams_qwen4.cpp [HIP] q4_ph128_decide missing v_heads*s_dim == b.wo.n_in guard"))
    else:
        if not re.search(r"resolve_can_perhead128_wo\s*\(\s*\)", single_blk):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_CAN_PH128", "seams_qwen4.cpp [HIP] single-seq GDN missing resolve_can_perhead128_wo()"))
        if not re.search(r"can_ph128\s*\(\s*b\.wo\.p\s*,", single_blk):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_CAN_CALL", "seams_qwen4.cpp [HIP] single-seq GDN missing can_ph128(b.wo.p, ...) gate"))
        if not re.search(r"arm_ph128\s*\(\s*e->gated_\s*,\s*e->q8_\s*,", single_blk):
            findings.append(
                Finding(
                    "R3_SEAMS_Q4_HIP_MISSING_ARM_PH128",
                    "seams_qwen4.cpp [HIP] single-seq GDN unlocked use_ph128 without arm_ph128(e->gated_, e->q8_, ...) -> garbage wo input!",
                )
            )
        if not re.search(r"e->v_heads_\s*\*\s*e->s_dim_\s*==\s*int\s*\(\s*b\.wo\.n_in\s*\)", single_blk):
            findings.append(Finding("R3_SEAMS_Q4_HIP_MISSING_DIM_GUARD", "seams_qwen4.cpp [HIP] single-seq GDN missing v_heads*s_dim == b.wo.n_in guard"))

    # Zero MUSA-only symbol leaks in HIP_CXX_HOST single-seq block & whole file
    forbidden_musa_syms = (
        "musa_gdn_vsplit_wo_mode",
        "musa_gdn_vsplit_wo_eligible",
        "musa_gdn_vsplit_wo_decode",
        "musa_gdn_vsplit_wo_gate_decode",
        "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
        "leap_gdn_raw_fp16_prewarm_barrier",
    )
    for sym in forbidden_musa_syms:
        if re.search(rf"\b{re.escape(sym)}\b", sq4_hip):
            findings.append(Finding("R3_SEAMS_Q4_MUSA_SYM_LEAK", f"seams_qwen4.cpp [HIP] leaks MUSA-only symbol `{sym}`"))

    # Closure check: if HIP single-seq block calls musa_wo_perhead128_enabled(), it MUST be defined in HIP_CXX_HOST!
    if re.search(r"\bmusa_wo_perhead128_enabled\s*\(", single_blk):
        if not extract_function_def(sq4_hip, "musa_wo_perhead128_enabled"):
            findings.append(
                Finding(
                    "R3_SEAMS_Q4_HIP_UNDEFINED_HELPER",
                    "seams_qwen4.cpp [HIP] calls musa_wo_perhead128_enabled() which is compiled out under #if __MUSA_BUILD__!",
                )
            )

    # MUSA regression guard: MUSA single-seq must keep both can_ph128 and arm_ph128
    m_r1_m = re.search(r"leap_q4_gdn_raw_fp16_state_only_r1\s*\(", sq4_musa)
    if not m_r1_m:
        findings.append(Finding("R3_SEAMS_Q4_MUSA_BROKEN", "MUSA_CXX_HOST missing single-seq GDN path"))
    else:
        bs_m = sq4_musa.rfind("if (fused_ok)", 0, m_r1_m.start())
        ob_m = sq4_musa.find("{", bs_m)
        cb_m = find_balanced(sq4_musa, ob_m, "{", "}")
        m_blk = sq4_musa[ob_m:cb_m + 1] if cb_m > ob_m else ""
        has_legacy = "arm_ph128(" in m_blk and "can_ph128(" in m_blk
        has_decide = "q4_ph128_decide(" in m_blk and "ph128.arm(" in m_blk
        if not (has_legacy or has_decide):
            findings.append(Finding("R3_SEAMS_Q4_MUSA_REGRESSION", "MUSA_CXX_HOST lost can_ph128/arm_ph128"))

    return findings


# ---------------------------------------------------------------------------
# R4 Real hipcc --offload-arch=gfx1030 -S ISA Hard Gates
# ---------------------------------------------------------------------------

def compile_gfx1030_isa(src_path: Path, include_dirs: Sequence[Path]) -> Tuple[Optional[Dict[str, KernelIsaStats]], str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return None, f"hipcc not found at {hipcc}"
    with tempfile.TemporaryDirectory(prefix="r21b_isa_") as td:
        out_s = Path(td) / f"{src_path.stem}.s"
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-S", "--cuda-device-only",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            *[f"-I{d}" for d in include_dirs],
            str(src_path), "-o", str(out_s),
        ]
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=240)
        if p.returncode != 0:
            return None, f"hipcc failed on {src_path.name} rc={p.returncode}:\n{p.stderr[-2500:]}"
        asm = out_s.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    m_yaml = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm, re.DOTALL)
    if m_yaml:
        for blk in re.split(r"(?m)^\s*-\s+(?=\.)", m_yaml.group(1)):
            m_nm = re.search(r"(?m)^\s*\.name:\s*['\"]?([^'\"\s]+)['\"]?", blk)
            if not m_nm:
                continue
            ent = meta.setdefault(m_nm.group(1), {})
            for key, fld in (
                (".vgpr_count:", "vgpr"),
                (".sgpr_count:", "sgpr"),
                (".vgpr_spill_count:", "spill_v"),
                (".sgpr_spill_count:", "spill_s"),
                (".private_segment_fixed_size:", "priv"),
                (".group_segment_fixed_size:", "lds"),
            ):
                mv = re.search(rf"{re.escape(key)}\s*(\d+)", blk)
                if mv:
                    ent[fld] = int(mv.group(1))

    stats: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm, flags=re.M):
        mg = re.match(r"^\s*\.globl\s+(_Z\S+)", sec)
        if not mg:
            continue
        sym = mg.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta.get(sym, {})
        stats[sym] = KernelIsaStats(
            name=sym,
            vgpr=md.get("vgpr", -1),
            sgpr=md.get("sgpr", -1),
            spill_v=md.get("spill_v", 0),
            spill_s=md.get("spill_s", 0),
            priv=md.get("priv", 0),
            lds=md.get("lds", 0),
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
        )
    return stats, ""


# ---------------------------------------------------------------------------
# R5 Self-Contained Canonical Golden Bundle (0-FP) + 12 Single-Fault Mutants
# ---------------------------------------------------------------------------

GOLDEN_QWEN4_HIP = r"""
bool q4_prep_fp16_heads_ok(int n_head, int n_kv) noexcept {
    return (n_head == 16 && n_kv == 2) || (n_head == 8 && n_kv == 1) ||
           (n_head == 6 && n_kv == 1) || (n_head == 4 && n_kv == 2);
}
"""

GOLDEN_QSA_HIP = r"""
template <bool Selected, bool DirectSplit1>
__device__ __forceinline__ void ov_fp16_scan_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_row,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ rec,
    float* __restrict__ out_row,
    int heads,
    int kv_heads,
    int kh,
    int split,
    int splits,
    int stride,
    int n_keys,
    float scale,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx) {
#if defined(__HIP_PLATFORM_AMD__)
    const int tid = int(threadIdx.x);
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const int gqa = heads / kv_heads;
    const bool active_h = (hh < gqa);
    if (tid < 8) {
        sm.s_ts[tid] = make_float2(-INFINITY, 0.0f);
    }
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_h) {
        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;
        const float4* qlo = reinterpret_cast<const float4*>(q_h + size_t(l16 * 8));
        const float4* qhi = reinterpret_cast<const float4*>(q_h + 128u + size_t(l16 * 8));
        q0 = qlo[0]; q1 = qlo[1]; q2 = qhi[0]; q3 = qhi[1];
    }
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? min(clamped_keys, beg + chunk) : beg;
    const size_t kv_row_u4 = size_t(kv_heads) * 32u;
    const uint4* kc_u4 = reinterpret_cast<const uint4*>(kc) + size_t(kh) * 32u;
    const uint4* vc_u4 = reinterpret_cast<const uint4*>(vc) + size_t(kh) * 32u;
    __syncthreads();

    for (int t0 = beg; t0 < end; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, end - t0);
        if constexpr (Selected) {
            const int itid = int(threadIdx.x);
            if (itid < kTileKeys) {
                sm.s_ids[itid] = (itid < n_tile && sel_ids[t0 + itid] >= 0) ? sel_ids[t0 + itid] : -1;
            }
            __syncthreads();
        }
        const int n_octs = (n_tile + 7) >> 3;
        for (int g = 0; g < n_octs; ++g) {
            const int k0 = g << 3;
            const int ltid = int(threadIdx.x);
            const int kslot = ltid >> 5;
            const int lane32 = ltid & 31;
            const int k_pos0 = k0 + kslot;
            const int k_pos1 = k0 + 4 + kslot;
            int32_t kid0 = Selected ? ((k_pos0 < n_tile) ? sm.s_ids[k_pos0] : -1) : ((k_pos0 < n_tile) ? (t0 + k_pos0) : -1);
            int32_t kid1 = Selected ? ((k_pos1 < n_tile) ? sm.s_ids[k_pos1] : -1) : ((k_pos1 < n_tile) ? (t0 + k_pos1) : -1);
            sm.stage.k_load.kbuf[kslot][lane32] = (kid0 >= 0) ? kc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)] : make_uint4(0,0,0,0);
            sm.stage.k_load.kbuf[kslot + 4][lane32] = (kid1 >= 0) ? kc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)] : make_uint4(0,0,0,0);
            __syncthreads();
            auto store_k_weight = [&](int u, float dv) {
                const int kp = k0 + u;
                if (kp < n_tile) sm.weights[kp][hh] = (Selected && sm.s_ids[kp] < 0) ? -INFINITY : (dv * scale);
                else if (kp < kTileKeys) sm.weights[kp][hh] = -INFINITY;
            };
            for (int p = 0; p < 8; p += 4) {
                float d0 = fp16_hip_sub16_sum(fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 0], l16));
                float d1 = fp16_hip_sub16_sum(fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 1], l16));
                float d2 = fp16_hip_sub16_sum(fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 2], l16));
                float d3 = fp16_hip_sub16_sum(fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 3], l16));
                if (l16 == 0) {
                    store_k_weight(p + 0, d0); store_k_weight(p + 1, d1);
                    store_k_weight(p + 2, d2); store_k_weight(p + 3, d3);
                }
            }
            __syncthreads();
        }
        {
            bool valid_k = (l16 < n_tile) && (!Selected || sm.s_ids[l16] >= 0);
            const float sc_val = valid_k ? sm.weights[l16][hh] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[hh].x;
            const float old_sum = sm.s_ts[hh].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (valid_k && isfinite(new_top) && isfinite(sc_val)) ? fp16_expf(sc_val - new_top) : 0.0f;
            sm.weights[l16][hh] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (l16 == 0) { sm.s_ts[hh].x = new_top; sm.s_ts[hh].y = old_sum * sh + tsum; }
            a0.x *= sh; a0.y *= sh; a0.z *= sh; a0.w *= sh;
            a1.x *= sh; a1.y *= sh; a1.z *= sh; a1.w *= sh;
            a2.x *= sh; a2.y *= sh; a2.z *= sh; a2.w *= sh;
            a3.x *= sh; a3.y *= sh; a3.z *= sh; a3.w *= sh;
        }
        for (int g = 0; g < n_octs; ++g) {
            const int v0 = g << 3;
            const int ltid = int(threadIdx.x);
            const int vslot = ltid >> 5;
            const int lane32 = ltid & 31;
            const int v_pos0 = v0 + vslot;
            const int v_pos1 = v0 + 4 + vslot;
            int32_t kid0 = Selected ? ((v_pos0 < n_tile) ? sm.s_ids[v_pos0] : -1) : ((v_pos0 < n_tile) ? (t0 + v_pos0) : -1);
            int32_t kid1 = Selected ? ((v_pos1 < n_tile) ? sm.s_ids[v_pos1] : -1) : ((v_pos1 < n_tile) ? (t0 + v_pos1) : -1);
            sm.stage.v_phase.vbuf[vslot][lane32] = (kid0 >= 0) ? vc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)] : make_uint4(0,0,0,0);
            sm.stage.v_phase.vbuf[vslot + 4][lane32] = (kid1 >= 0) ? vc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)] : make_uint4(0,0,0,0);
            __syncthreads();
            for (int u = 0; u < 8; ++u) fp16_fma16_split(a0, a1, a2, a3, sm.weights[v0 + u][hh], sm.stage.v_phase.vbuf[u], l16);
            __syncthreads();
        }
    }
    const int etid = fp16_fresh_tid();
    const int ehh = etid >> 4;
    const int el16 = etid & 15;
    if (ehh >= gqa) return;
    const int head_idx = kh * gqa + ehh;
    if constexpr (!DirectSplit1) {
        float* r_dst = rec + size_t(head_idx) * size_t(stride) + size_t(split) * size_t(kFp16RecordFloats);
        if (el16 == 0) { r_dst[0] = sm.s_ts[ehh].x; r_dst[1] = sm.s_ts[ehh].y; }
        float2* dst_lo = reinterpret_cast<float2*>(r_dst + 2 + el16 * 8);
        dst_lo[0] = make_float2(a0.x, a0.y); dst_lo[1] = make_float2(a0.z, a0.w);
        dst_lo[2] = make_float2(a1.x, a1.y); dst_lo[3] = make_float2(a1.z, a1.w);
        float2* dst_hi = reinterpret_cast<float2*>(r_dst + 2 + 128 + el16 * 8);
        dst_hi[0] = make_float2(a2.x, a2.y); dst_hi[1] = make_float2(a2.z, a2.w);
        dst_hi[2] = make_float2(a3.x, a3.y); dst_hi[3] = make_float2(a3.z, a3.w);
        return;
    } else {
        const float sum_h = sm.s_ts[ehh].y;
        const float inv = (sum_h > 0.0f) ? fp16_rcpf(sum_h) : 0.0f;
        a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
        a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
        a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
        a3.x *= inv; a3.y *= inv; a3.z *= inv; a3.w *= inv;
        if (ph128_out != nullptr && qg_gate_base != nullptr && ph128_total_rows > 0) {
            const float* qg_h = qg_gate_base + (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
            const float4* glo = reinterpret_cast<const float4*>(qg_h + size_t(el16 * 8));
            const float4* ghi = reinterpret_cast<const float4*>(qg_h + 128u + size_t(el16 * 8));
            auto mul_sig4 = [](float4& v, float4 g) {
                v.x *= fp16_sigmoidf(g.x); v.y *= fp16_sigmoidf(g.y);
                v.z *= fp16_sigmoidf(g.z); v.w *= fp16_sigmoidf(g.w);
            };
            mul_sig4(a0, glo[0]); mul_sig4(a1, glo[1]); mul_sig4(a2, ghi[0]); mul_sig4(a3, ghi[1]);
            auto peak4 = [](float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); };
            const float am0 = fp16_hip_sub16_max(fmaxf(peak4(a0), peak4(a1)));
            const float am1 = fp16_hip_sub16_max(fmaxf(peak4(a2), peak4(a3)));
            const bool nz0 = (am0 > 0.0f), nz1 = (am1 > 0.0f);
            uint32_t lsum0 = 0u, lsum1 = 0u;
            uint2 p0{fp16_pack4_u8(a0, nz0 ? (127.0f / am0) : 0.0f, nz0, lsum0),
                     fp16_pack4_u8(a1, nz0 ? (127.0f / am0) : 0.0f, nz0, lsum0)};
            uint2 p1{fp16_pack4_u8(a2, nz1 ? (127.0f / am1) : 0.0f, nz1, lsum1),
                     fp16_pack4_u8(a3, nz1 ? (127.0f / am1) : 0.0f, nz1, lsum1)};
            const size_t n_in_ph = size_t(heads) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            uint8_t* dst_head = base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u;
            *reinterpret_cast<uint2*>(dst_head + size_t(el16 * 8)) = p0;
            *reinterpret_cast<uint2*>(dst_head + 128u + size_t(el16 * 8)) = p1;
            const uint32_t tot_u0 = fp16_hip_sub16_sum_u32(lsum0);
            const uint32_t tot_u1 = fp16_hip_sub16_sum_u32(lsum1);
            if (el16 == 0) {
                const size_t n_heads_ph = size_t(heads) * 2u;
                float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
                int32_t* h_bias = reinterpret_cast<int32_t*>(base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                const size_t slot0 = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2);
                h_scale[slot0 + 0u] = nz0 ? (am0 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 0u] = int32_t(131072u - (tot_u0 << 3));
                h_scale[slot0 + 1u] = nz1 ? (am1 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 1u] = int32_t(131072u - (tot_u1 << 3));
            }
            return;
        }
        float* out_h = out_row + size_t(head_idx) * 256u;
        reinterpret_cast<float4*>(out_h + size_t(el16 * 8))[0] = a0;
        reinterpret_cast<float4*>(out_h + size_t(el16 * 8))[1] = a1;
        reinterpret_cast<float4*>(out_h + 128u + size_t(el16 * 8))[0] = a2;
        reinterpret_cast<float4*>(out_h + 128u + size_t(el16 * 8))[1] = a3;
    }
#else
    const int gqa = heads / kv_heads;
    const int hh = int(threadIdx.x) >> 4;
    const bool active_h = (hh < gqa);
    if (active_h) {
        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;
        (void)q_h;
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void ov_fp16_qhead_direct1_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ out_head,
    int heads,
    int kv_heads,
    int head_idx,
    int n_keys,
    float scale,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx) {
    const int tid = int(threadIdx.x);
    const int gqa = heads / kv_heads;
    const int kh = (gqa == 8) ? (head_idx >> 3) : (head_idx / gqa);
    const float2 q_raw = reinterpret_cast<const float2*>(q_head)[tid];
    const float2 q_val = make_float2(q_raw.x * scale, q_raw.y * scale);
    float2 acc = make_float2(0.0f, 0.0f);
    if (tid == 0) { sm.s_ts[0] = make_float2(-INFINITY, 0.0f); sm.shrink[0] = 0.0f; }
    const size_t kv_step = size_t(kv_heads) * 128u;
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(kc);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(vc);
    for (int t0 = 0; t0 < n_keys; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, n_keys - t0);
        const int n_quads = (n_tile + 3) >> 2;
        for (int q = 0; q < n_quads; ++q) {
            const int k0 = t0 + (q << 2);
            const int u_max = min(4, n_keys - k0);
            const size_t k_off = (size_t(k0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            { const float2 kv0 = fp16_unpack_h2(k_u32[k_off]); d0 = fmaf(q_val.x, kv0.x, q_val.y * kv0.y); }
            if (u_max > 1) { const float2 kv1 = fp16_unpack_h2(k_u32[k_off + kv_step]); d1 = fmaf(q_val.x, kv1.x, q_val.y * kv1.y); }
            if (u_max > 2) { const float2 kv2 = fp16_unpack_h2(k_u32[k_off + 2u * kv_step]); d2 = fmaf(q_val.x, kv2.x, q_val.y * kv2.y); }
            if (u_max > 3) { const float2 kv3 = fp16_unpack_h2(k_u32[k_off + 3u * kv_step]); d3 = fmaf(q_val.x, kv3.x, q_val.y * kv3.y); }
            d0 = fp16_hip_wave32_sum(d0);
            if (u_max > 1) d1 = fp16_hip_wave32_sum(d1);
            if (u_max > 2) d2 = fp16_hip_wave32_sum(d2);
            if (u_max > 3) d3 = fp16_hip_wave32_sum(d3);
            if ((tid & 31) == 0) {
                const int w = tid >> 5;
                sm.stage.k_phase.red[0][w] = d0;
                if (u_max > 1) sm.stage.k_phase.red[1][w] = d1;
                if (u_max > 2) sm.stage.k_phase.red[2][w] = d2;
                if (u_max > 3) sm.stage.k_phase.red[3][w] = d3;
            }
            __syncthreads();
            if (tid < u_max) {
                const float* rrow = sm.stage.k_phase.red[tid];
                sm.weights[(q << 2) + tid][0] = (rrow[0] + rrow[1]) + (rrow[2] + rrow[3]);
            }
            if (q + 1 < n_quads) __syncthreads();
        }
        __syncthreads();
        if (tid < 32) {
            const float sc_val = (tid < n_tile) ? sm.weights[tid][0] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[0].x;
            const float old_sum = sm.s_ts[0].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (tid < n_tile && isfinite(new_top) && isfinite(sc_val)) ? fp16_expf(sc_val - new_top) : 0.0f;
            if (tid < n_tile) sm.weights[tid][1] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (tid == 0) { sm.shrink[0] = sh; sm.s_ts[0].x = new_top; sm.s_ts[0].y = old_sum * sh + tsum; }
        }
        __syncthreads();
        acc.x *= sm.shrink[0]; acc.y *= sm.shrink[0];
        size_t v_off = (size_t(t0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
        for (int k = 0; k < n_tile; ++k) {
            const float w = sm.weights[k][1];
            const float2 vv = fp16_unpack_h2(v_u32[v_off]);
            acc.x = fmaf(w, vv.x, acc.x); acc.y = fmaf(w, vv.y, acc.y);
            v_off += kv_step;
        }
    }
    __syncthreads();
    const float sum_val = (n_keys > 0) ? sm.s_ts[0].y : 0.0f;
    const float inv_sum = (sum_val > 0.0f) ? fp16_rcpf(sum_val) : 0.0f;
    acc.x *= inv_sum; acc.y *= inv_sum;
    if (qg_gate_base != nullptr && ph128_out != nullptr && ph128_total_rows > 0) {
        const float* qg_h = qg_gate_base + (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
        const float2 gv = reinterpret_cast<const float2*>(qg_h)[tid];
        acc.x *= fp16_sigmoidf(gv.x); acc.y *= fp16_sigmoidf(gv.y);
        const int grp = tid >> 6;
        const float wmax = fp16_hip_wave32_max(fmaxf(fabsf(acc.x), fabsf(acc.y)));
        if ((tid & 31) == 0) sm.shrink[tid >> 5] = wmax;
        __syncthreads();
        const float am = fmaxf(sm.shrink[grp * 2], sm.shrink[grp * 2 + 1]);
        const bool nz = (am > 0.0f);
        const float q_inv = nz ? (127.0f / am) : 0.0f;
        auto quant1 = [&](float v) -> uint32_t {
            int qi = max(-127, min(127, fp16_float2int_rn(v * q_inv)));
            return uint32_t(qi + 128);
        };
        const uint32_t b0 = quant1(acc.x), b1 = quant1(acc.y);
        const size_t n_in_ph = size_t(heads) * 256u;
        uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
        reinterpret_cast<uint16_t*>(base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u)[tid] =
            static_cast<uint16_t>(b0 | (b1 << 8));
        uint32_t* s_u = reinterpret_cast<uint32_t*>(&sm.stage.k_phase.red[0][0]);
        const uint32_t wsum = fp16_hip_wave32_sum_u32(b0 + b1);
        if ((tid & 31) == 0) s_u[tid >> 5] = wsum;
        __syncthreads();
        if (tid < 2) {
            const uint32_t tot_u = s_u[tid * 2] + s_u[tid * 2 + 1];
            const float am_grp = fmaxf(sm.shrink[tid * 2], sm.shrink[tid * 2 + 1]);
            const size_t n_heads_ph = size_t(heads) * 2u;
            float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
            int32_t* h_bias = reinterpret_cast<int32_t*>(base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx) * 2u + size_t(tid);
            h_scale[slot] = (am_grp > 0.0f) ? (am_grp * (1.0f / 127.0f)) : 0.0f;
            h_bias[slot] = int32_t(131072u - (tot_u << 3));
        }
        return;
    }
    reinterpret_cast<float2*>(out_head)[tid] = acc;
}

void q4_prep_fp16_musa(int n_head, int n_kv) {
    if (n_head == 8 && n_kv == 1) q4_prep_fp16_musa_kernel<8, 1><<<1, 256>>>();
    else if (n_head == 6 && n_kv == 1) q4_prep_fp16_musa_kernel<6, 1><<<1, 256>>>();
    else if (n_head == 4 && n_kv == 2) q4_prep_fp16_musa_kernel<4, 2><<<1, 256>>>();
    else q4_prep_fp16_musa_kernel<16, 2><<<1, 256>>>();
}
void q4_prep_fp16_window_musa(int n_head, int n_kv) {
    if (n_head == 8 && n_kv == 1) q4_prep_fp16_window_musa_kernel<8, 1><<<1, 256>>>();
    else if (n_head == 6 && n_kv == 1) q4_prep_fp16_window_musa_kernel<6, 1><<<1, 256>>>();
    else if (n_head == 4 && n_kv == 2) q4_prep_fp16_window_musa_kernel<4, 2><<<1, 256>>>();
    else q4_prep_fp16_window_musa_kernel<16, 2><<<1, 256>>>();
}
void q4_prep_fp16_rows_host_musa(int n_head, int n_kv) {
    if (n_head == 8 && n_kv == 1) q4_prep_fp16_rows_host4_musa_kernel<8, 1><<<1, 256>>>();
    else if (n_head == 6 && n_kv == 1) q4_prep_fp16_rows_host4_musa_kernel<6, 1><<<1, 256>>>();
    else if (n_head == 4 && n_kv == 2) q4_prep_fp16_rows_host4_musa_kernel<4, 2><<<1, 256>>>();
    else q4_prep_fp16_rows_host4_musa_kernel<16, 2><<<1, 256>>>();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (n_head == 8 && n_kv == 1) q4_prep_fp16_rows_host16_hip_kernel<8, 1><<<1, 256>>>();
    else if (n_head == 6 && n_kv == 1) q4_prep_fp16_rows_host16_hip_kernel<6, 1><<<1, 256>>>();
    else if (n_head == 4 && n_kv == 2) q4_prep_fp16_rows_host16_hip_kernel<4, 2><<<1, 256>>>();
    else q4_prep_fp16_rows_host16_hip_kernel<16, 2><<<1, 256>>>();
#endif
}
void attend_fp16_dense_musa(const float* query, const uint16_t* k_fp16, const uint16_t* v_fp16,
                            float* output, int heads, int kv_heads, long long pos, int tokens,
                            const long long* at, int max_keys) {
    if (!query || !k_fp16 || !v_fp16 || !output || tokens <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || (heads / kv_heads) < 1 || (heads / kv_heads) > 8 ||
        (!at && pos < 0) || (at && max_keys <= 0)) {
        std::abort();
    }
}
void attend_fp16_selected_musa(const float* query, const uint16_t* k_fp16, const uint16_t* v_fp16,
                               const int32_t* ids, const int32_t* counts, int capacity,
                               float* output, int heads, int kv_heads, int tokens) {
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        tokens <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || (heads / kv_heads) < 1 || (heads / kv_heads) > 8) {
        std::abort();
    }
}
void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads) {
    if (seqs.n > Fp16Seqs::kMax || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || (heads / kv_heads) < 1 || (heads / kv_heads) > 8) {
        std::abort();
    }
}
"""

GOLDEN_REPACK_HIP = r"""
__device__ __forceinline__ bool imma_expert_owned_by_rank(int32_t eid, int parity_rank) {
    if (parity_rank < 0) return true;
    if (parity_rank < 16) return (eid & 1) == parity_rank;
    const int world = parity_rank >> 4;
    const int rem = parity_rank & 15;
    return (world > 0) ? ((eid % world) == rem) : true;
}

template <bool SH_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_fast_rN_kernel(int32_t* d_ids_out, float* d_wts_out, int parity_rank) {
#if defined(__HIP_PLATFORM_AMD__)
    int32_t out_id = 0;
    float out_w = 1.0f;
    if (!imma_expert_owned_by_rank(out_id, parity_rank)) {
        out_id = -1;
        out_w = 0.0f;
    }
    d_ids_out[0] = out_id;
    d_wts_out[0] = out_w;
#else
    (void)d_ids_out; (void)d_wts_out; (void)parity_rank;
#endif
}
"""

GOLDEN_U4_HIP = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int THREADS, int R, int SX_STRIDE = 512>
__global__ void __launch_bounds__(THREADS, R == 16 ? 2 : 4)
imma_u4_c64_fw_perhead128_rN_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ h_scale,
                                    const int32_t* __restrict__ h_bias,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512);
    constexpr int kRowsPerCta = THREADS / 4;
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;
    int b64, lane_off;
    if constexpr (THREADS == 256) { b64 = int(blockIdx.x); lane_off = tid; }
    else { const int b32 = int(blockIdx.x); b64 = b32 >> 1; lane_off = (b32 & 1) * 128 + tid; }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ uint32_t smem[R * SX_STRIDE];
    for (int r = 0; r < R; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) smem[r * SX_STRIDE + i] = xr[i];
    }
    __syncthreads();
    float acc_f[R];
    for (int r = 0; r < R; ++r) acc_f[r] = 0.0f;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t wsu_g = 0u;
        auto accum_wsu = [&](uint32_t ww) {
            wsu_g = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
            wsu_g = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
        };
        accum_wsu(w_cur.x); accum_wsu(w_cur.y); accum_wsu(w_cur.z); accum_wsu(w_cur.w);
        const uint32_t wsu7 = wsu_g << 7;
        auto run_row4 = [&](int r0, float& f0, float& f1, float& f2, float& f3) {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            auto dp4_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
                const uint32_t* xp = smem + r0 * SX_STRIDE + ko + off;
                d0 = __dp4a(lo, xp[0 * SX_STRIDE + 0], d0); d0 = __dp4a(hi, xp[0 * SX_STRIDE + 4], d0);
                d1 = __dp4a(lo, xp[1 * SX_STRIDE + 0], d1); d1 = __dp4a(hi, xp[1 * SX_STRIDE + 4], d1);
                d2 = __dp4a(lo, xp[2 * SX_STRIDE + 0], d2); d2 = __dp4a(hi, xp[2 * SX_STRIDE + 4], d2);
                d3 = __dp4a(lo, xp[3 * SX_STRIDE + 0], d3); d3 = __dp4a(hi, xp[3 * SX_STRIDE + 4], d3);
            };
            dp4_w(w_cur.x, 0); dp4_w(w_cur.y, 8); dp4_w(w_cur.z, 16); dp4_w(w_cur.w, 24);
            auto fin1 = [&](int r, uint32_t dv, float& acc) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t h_off = uint32_t(ri * k128 + kt);
                const int32_t hb = ((k4 == 0) ? -1 : 0) & h_bias[h_off];
                acc = fmaf(float(int32_t(dv - wsu7) + hb), h_scale[h_off], acc);
            };
            fin1(r0 + 0, d0, f0); fin1(r0 + 1, d1, f1); fin1(r0 + 2, d2, f2); fin1(r0 + 3, d3, f3);
        };
        run_row4(0, acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
        if constexpr (R >= 8) run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
        if constexpr (R == 16) {
            run_row4(8, acc_f[8], acc_f[9], acc_f[10], acc_f[11]);
            run_row4(12, acc_f[12], acc_f[13], acc_f[14], acc_f[15]);
        }
        w_cur = w_nxt;
    }
    for (int r = 0; r < R; ++r) {
        acc_f[r] += __shfl_xor(acc_f[r], 1, 32);
        acc_f[r] += __shfl_xor(acc_f[r], 2, 32);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
            for (int r = 0; r < R; ++r) {
                if (r == 0 || row_base + r < rows) y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;
            }
        }
    }
}
#endif

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const bool hip_nin_ok = ((w.n_in >= 1024 && w.n_in <= 2048 && (w.n_in & 255) == 0) || w.n_in == 4096);
    if (px.n_in != w.n_in || !hip_nin_ok || px.rows < 1 || px.rows > 16) return false;
#else
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
#endif
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in <= 2048) {
        if (px.rows <= 4) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
    if (px.rows > 8) return false;
#endif
    const unsigned blocks8 = unsigned(n_pad >> 3);
    if (px.rows <= 4) {
        imma_u4_c64_perhead128_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 8) {
        imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else {
        imma_u4_c64_perhead128_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    }
    return true;
}
"""

GOLDEN_SEAMS_Q4 = r"""
#if defined(__MUSA_BUILD__)
bool musa_wo_perhead128_enabled() noexcept { return true; }
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
CanPerHead128WoFn resolve_can_perhead128_wo() noexcept { return nullptr; }
ArmPendingPerHead128Fn resolve_arm_pending_perhead128() noexcept { return nullptr; }
#endif
void run_single_seq() {
    if (fused_ok) {
        void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
#if defined(__MUSA_BUILD__)
        if (musa_gdn_vsplit_wo_mode() > 0) return;
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();
        const ArmPendingPerHead128Fn arm_ph128 = resolve_arm_pending_perhead128();
#if defined(__MUSA_BUILD__)
        const bool ph128_env_ok = musa_wo_perhead128_enabled();
        constexpr int kMaxPh128Rows = 8;
#else
        const bool ph128_env_ok = true;
        constexpr int kMaxPh128Rows = 16;
#endif
        const bool use_ph128 = ph128_env_ok && raw_wo_q8 == nullptr &&
            !e->opt_.dump && e->q8_ != nullptr && n >= 1 && n <= kMaxPh128Rows &&
            (e->v_heads_ * e->s_dim_ == int(b.wo.n_in)) &&
            can_ph128 != nullptr && arm_ph128 != nullptr &&
            can_ph128(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
#else
        const bool use_ph128 = false;
#endif
        if (n == 1) {
            leap_q4_gdn_raw_fp16_state_only_r1(use_ph128);
        } else {
            leap_q4_gdn_raw_fp16_state_only_rN(use_ph128);
        }
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (use_ph128) {
            arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
        }
#endif
        e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
        return;
    }
}
"""


def _replace_once(src: str, old: str, new: str) -> str:
    idx = src.find(old)
    assert idx >= 0, f"mutant anchor not found: {old!r}"
    return src[:idx] + new + src[idx + len(old):]


# ---------------------------------------------------------------------------
# Unittest Suite (5 CCT Tests covering R1..R5)
# ---------------------------------------------------------------------------

class TestWaveR21bTp3GeometryKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qsa_src = SRC_QSA_HIP.read_text(encoding="utf-8")
        cls.qwen4_src = SRC_QWEN4_HIP.read_text(encoding="utf-8")
        cls.repack_src = SRC_REPACK_HIP.read_text(encoding="utf-8")
        cls.u4_src = SRC_U4_HIP.read_text(encoding="utf-8")
        cls.seams_q4_src = SRC_SEAMS_Q4.read_text(encoding="utf-8")

    def test_01_r1_qsa_non8_gqa_static_dispatch_and_128t_asan_sim(self) -> None:
        """{R1}: QSA (6,1)/(4,2) head guards, 4-family prep dispatch & live 128T ASan+UBSan OOB/accuracy sim."""
        f_static = audit_r1_qsa_static_and_host(self.qwen4_src, self.qsa_src)
        self.assertEqual(f_static, [], f"R1 static/host QSA non-8-GQA failures:\n{f_static}")
        f_sim = run_r1_qsa_128t_live_sim(self.qsa_src)
        self.assertEqual(f_sim, [], f"R1 live 128T ASan+UBSan QSA simulation failures:\n{f_sim}")

    def test_02_r2_router_mod3_parity_truth_table_and_wave32_sim(self) -> None:
        """{R2}: imma_expert_owned_by_rank mod-3 / TP2 truth table, zero bit-and-1 leaks, & Wave32 0-ULP sum invariance."""
        f = audit_r2_router_mod3(self.repack_src)
        self.assertEqual(f, [], f"R2 router mod-3 parity failures:\n{f}")

    def test_03_r3_perhead128_nin_relax_and_seams_qwen4_single_seq(self) -> None:
        """{R3}: PerHead128 n_in in {1024,1280,1536,2048,4096} + reject 2304, live 128T 0-ULP sim, & single-seq GDN ph128."""
        f = audit_r3_perhead128_and_seams_qwen4(self.u4_src, self.seams_q4_src)
        self.assertEqual(f, [], f"R3 PerHead128 / seams_qwen4 failures:\n{f}")

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R3, R4}: Real hipcc --offload-arch=gfx1030 -O3 -S ISA gates across all 3 .hip TUs."""
        qsa_stats, qsa_err = compile_gfx1030_isa(
            SRC_QSA_HIP, [TQ_INC_DIR, KV_RT_INC_DIR, HIP_COMPAT_DIR, UPSTREAM_INC_DIR]
        )
        self.assertIsNotNone(qsa_stats, f"qsa_fp16_musa.hip hipcc compile failed:\n{qsa_err}")
        assert qsa_stats is not None

        isa_fails: List[str] = []
        # All 4 prep families must emit <6,1>, <4,2>, <8,1>, <16,2>
        prep_families = (
            "q4_prep_fp16_musa_kernel",
            "q4_prep_fp16_window_musa_kernel",
            "q4_prep_fp16_rows_host4_musa_kernel",
            "q4_prep_fp16_rows_host16_hip_kernel",
        )
        geom_tags = ("ILi6ELi1EE", "ILi4ELi2EE", "ILi8ELi1EE", "ILi16ELi2EE")
        for fam in prep_families:
            for gtag in geom_tags:
                hits = [st for nm, st in qsa_stats.items() if fam in nm and gtag in nm]
                if not hits:
                    isa_fails.append(f"MISSING {fam}<{gtag}> in qsa_fp16_musa.hip gfx1030 asm")
                    continue
                for st in hits:
                    if st.vgpr <= 0 or st.vgpr > 64 or st.spill_v != 0 or st.spill_s != 0 or st.priv != 0 or st.flat_all != 0:
                        isa_fails.append(f"ISA_FAIL {st}")

        # All ov_fp16_* scan/direct1 kernels must stay <= 64 VGPR, 0 spill, 0 priv, 0 flat
        ov_hits = [st for nm, st in qsa_stats.items() if "ov_fp16_" in nm]
        self.assertGreaterEqual(len(ov_hits), 6, "expected >= 6 ov_fp16_* kernels in qsa_fp16_musa.hip")
        for st in ov_hits:
            if st.vgpr <= 0 or st.vgpr > 64 or st.spill_v != 0 or st.spill_s != 0 or st.priv != 0 or st.flat_all != 0:
                isa_fails.append(f"OV_ISA_FAIL {st}")

        # imma_repack.hip router_shgate_fast_rN_kernel: <= 64 VGPR, 0 spill, 0 priv, 0 flat
        rep_stats, rep_err = compile_gfx1030_isa(
            SRC_REPACK_HIP, [HIP_COMPAT_DIR, UPSTREAM_INC_DIR, GROUPED_MOE_SRC_DIR]
        )
        self.assertIsNotNone(rep_stats, f"imma_repack.hip hipcc compile failed:\n{rep_err}")
        assert rep_stats is not None
        rt_hits = [st for nm, st in rep_stats.items() if "imma_u8_router_shgate_fast_rN_kernel" in nm]
        self.assertGreaterEqual(len(rt_hits), 4, "expected >= 4 imma_u8_router_shgate_fast_rN_kernel instances")
        for st in rt_hits:
            if st.vgpr <= 0 or st.vgpr > 64 or st.spill_v != 0 or st.spill_s != 0 or st.priv != 0 or st.flat_all != 0:
                isa_fails.append(f"ROUTER_ISA_FAIL {st}")

        # imma_u4_experts.hip fw_perhead128<128, {4,8,16}, 512>: <= 64 VGPR, 0 spill, 0 priv, 0 flat, LDS == R*2048
        u4_stats, u4_err = compile_gfx1030_isa(
            SRC_U4_HIP, [HIP_COMPAT_DIR, UPSTREAM_INC_DIR, GROUPED_MOE_SRC_DIR]
        )
        self.assertIsNotNone(u4_stats, f"imma_u4_experts.hip hipcc compile failed:\n{u4_err}")
        assert u4_stats is not None
        for r_val in (4, 8, 16):
            hits = [
                st for nm, st in u4_stats.items()
                if "imma_u4_c64_fw_perhead128_rN_kernel" in nm and f"ILi128ELi{r_val}ELi512EE" in nm
            ]
            if not hits:
                isa_fails.append(f"MISSING fw_perhead128<128,{r_val},512>")
                continue
            st = hits[0]
            if (
                st.vgpr <= 0 or st.vgpr > 64 or st.spill_v != 0 or st.spill_s != 0
                or st.priv != 0 or st.flat_all != 0 or st.lds != r_val * 2048
            ):
                isa_fails.append(f"PH128_ISA_FAIL<R={r_val}> {st}")

        self.assertEqual(isa_fails, [], "R4 gfx1030 ISA hard gate failures:\n" + "\n".join(isa_fails))

    def test_05_r5_golden_zero_fp_and_12_mutant_kill_matrix(self) -> None:
        """{R1, R2, R3, R5}: Canonical golden bundle 0-FP proof + 12/12 single-fault adversarial mutant kill matrix."""
        # 1. Verify Canonical Golden Bundle has ZERO false positives across static + live C++20 128T ASan+UBSan
        g_r1_s = audit_r1_qsa_static_and_host(GOLDEN_QWEN4_HIP, GOLDEN_QSA_HIP)
        self.assertEqual(g_r1_s, [], f"Golden R1 static FP: {g_r1_s}")
        g_r1_sim = run_r1_qsa_128t_live_sim(GOLDEN_QSA_HIP)
        self.assertEqual(g_r1_sim, [], f"Golden R1 128T sim FP: {g_r1_sim}")
        g_r2 = audit_r2_router_mod3(GOLDEN_REPACK_HIP)
        self.assertEqual(g_r2, [], f"Golden R2 FP: {g_r2}")
        g_r3 = audit_r3_perhead128_and_seams_qwen4(GOLDEN_U4_HIP, GOLDEN_SEAMS_Q4)
        self.assertEqual(g_r3, [], f"Golden R3 FP: {g_r3}")

        # 2. 12 Single-Fault Adversarial Mutant Kill Matrix (each kills a realistic lazy DevOps shortcut)
        mutants: List[Tuple[str, Callable[[], List[Finding]], str]] = [
            (
                "M01_Q4_HEADS_OK_DROPS_4_2",
                lambda: audit_r1_qsa_static_and_host(
                    _replace_once(GOLDEN_QWEN4_HIP, " || (n_head == 4 && n_kv == 2)", ""),
                    GOLDEN_QSA_HIP,
                ),
                "R1_Q4_HEADS_OK_FAIL",
            ),
            (
                "M02_QSA_PREP_HOST16_DROPS_6_1",
                lambda: audit_r1_qsa_static_and_host(
                    GOLDEN_QWEN4_HIP,
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "else if (n_head == 6 && n_kv == 1) q4_prep_fp16_rows_host16_hip_kernel<6, 1><<<1, 256>>>();",
                        "",
                    ),
                ),
                "R1_QSA_PREP_GEOM_MISSING",
            ),
            (
                "M03_QSA_ATTEND_SEQS_STILL_8X",
                lambda: audit_r1_qsa_static_and_host(
                    GOLDEN_QWEN4_HIP,
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads) {\n"
                        "    if (seqs.n > Fp16Seqs::kMax || heads <= 0 || kv_heads <= 0 ||\n"
                        "        (heads % kv_heads) != 0 || (heads / kv_heads) < 1 || (heads / kv_heads) > 8) {",
                        "void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads) {\n"
                        "    if (seqs.n > Fp16Seqs::kMax || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8) {",
                    ),
                ),
                "R1_QSA_ATTEND_GUARD_STILL_8X",
            ),
            (
                "M04_LIVE_OV_SCAN_DROPS_HH_GUARD_ASAN_OOB",
                lambda: run_r1_qsa_128t_live_sim(
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "    if (active_h) {\n"
                        "        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;",
                        "    if (true) {\n"
                        "        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;",
                    )
                ),
                "R1_SIM_EXEC_FAIL",
            ),
            (
                "M05_LIVE_OV_SCAN_KH_STILL_MUL8",
                lambda: run_r1_qsa_128t_live_sim(
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;",
                        "const float* q_h = q_row + size_t(kh * 8 + hh) * 256u;",
                    )
                ),
                "R1_SIM_EXEC_FAIL",
            ),
            (
                "M06_LIVE_DIRECT1_KH_STILL_SHR3",
                lambda: run_r1_qsa_128t_live_sim(
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "const int kh = (gqa == 8) ? (head_idx >> 3) : (head_idx / gqa);",
                        "const int kh = head_idx >> 3;",
                    )
                ),
                "R1_SIM_EXEC_FAIL",
            ),
            (
                "M07_OV_SCAN_MUSA_KH_MUL8_RESIDUAL",
                lambda: audit_r1_qsa_static_and_host(
                    GOLDEN_QWEN4_HIP,
                    _replace_once(
                        GOLDEN_QSA_HIP,
                        "    if (active_h) {\n"
                        "        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;\n"
                        "        (void)q_h;",
                        "    if (active_h) {\n"
                        "        const float* q_h = q_row + size_t(kh * 8 + hh) * 256u;\n"
                        "        (void)q_h;",
                    ),
                ),
                "R1_OV_SCAN_KH_MUL8_RESIDUAL",
            ),
            (
                "M08_ROUTER_HARDCODED_BITAND1_LEAK",
                lambda: audit_r2_router_mod3(
                    _replace_once(
                        GOLDEN_REPACK_HIP,
                        "if (!imma_expert_owned_by_rank(out_id, parity_rank)) {",
                        "if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {",
                    )
                ),
                "R2_HARDCODED_BITAND1_LEAK",
            ),
            (
                "M09_LIVE_ROUTER_MOD3_WRONG_REM_DECODE",
                lambda: audit_r2_router_mod3(
                    _replace_once(
                        GOLDEN_REPACK_HIP,
                        "return (world > 0) ? ((eid % world) == rem) : true;",
                        "return (world > 0) ? ((eid & 1) == rem) : true;",
                    )
                ),
                "R2_LIVE_MOD3_SIM_FAIL",
            ),
            (
                "M10_PERHEAD128_ACCEPTS_2304_SILENT_TRUNCATION",
                lambda: audit_r3_perhead128_and_seams_qwen4(
                    _replace_once(
                        GOLDEN_U4_HIP,
                        "const bool hip_nin_ok = ((w.n_in >= 1024 && w.n_in <= 2048 && (w.n_in & 255) == 0) || w.n_in == 4096);",
                        "const bool hip_nin_ok = (w.n_in >= 1024 && w.n_in <= 4096 && (w.n_in & 255) == 0);",
                    ),
                    GOLDEN_SEAMS_Q4,
                ),
                "R3_PH128_HIP_DISPATCH_FAIL",
            ),
            (
                "M11_SEAMS_Q4_HIP_STILL_HARDCODES_USE_PH128_FALSE",
                lambda: audit_r3_perhead128_and_seams_qwen4(
                    GOLDEN_U4_HIP,
                    _replace_once(
                        GOLDEN_SEAMS_Q4,
                        "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\n"
                        "        const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();",
                        "#if defined(__MUSA_BUILD__)\n"
                        "        const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();",
                    ),
                ),
                "R3_SEAMS_Q4_HIP_USE_PH128_HARDCODED_FALSE",
            ),
            (
                "M12_SEAMS_Q4_HIP_FORGETS_ARM_PH128",
                lambda: audit_r3_perhead128_and_seams_qwen4(
                    GOLDEN_U4_HIP,
                    _replace_once(
                        GOLDEN_SEAMS_Q4,
                        "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\n"
                        "        if (use_ph128) {\n"
                        "            arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);",
                        "#if defined(__MUSA_BUILD__)\n"
                        "        if (use_ph128) {\n"
                        "            arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);",
                    ),
                ),
                "R3_SEAMS_Q4_HIP_MISSING_ARM_PH128",
            ),
        ]

        escaped: List[str] = []
        for mname, runner, exp_rule in mutants:
            res = runner()
            if not res:
                escaped.append(f"{mname} ESCAPED (0 findings; expected {exp_rule})")
            elif not any(f.rule == exp_rule for f in res):
                escaped.append(f"{mname} wrong kill rules {[f.rule for f in res]} (expected {exp_rule})")
            elif any("COMPILE_FAIL" in f.detail for f in res):
                escaped.append(f"{mname} killed by harness COMPILE_FAIL instead of real behavioral check: {res}")
        self.assertEqual(escaped, [], "Adversarial mutant kill matrix failures:\n" + "\n".join(escaped))


if __name__ == "__main__":
    unittest.main()
