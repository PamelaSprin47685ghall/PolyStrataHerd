"""Wave X16-B Independent Adversarial TDD RED Test Suite.

Ordered Requirement List (N = 4):
  R1_U3_STREAM128_R2_LEAN_0ULP_ORACLE
  R2_U3_GU_AND_DOWN_LEAN_SPARK_0SHFL
  R3_U3_SPLIT_SH_DEFAULT1_FAILCLOSED_CCT
  R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++20 harnesses + C++20 host __dp4a oracle +
subprocess CCT for HERD_MUSA_U3_SPLIT_SH + 12 surgical single-fault mutants).
Never touches remote GPU, never modifies source files.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import random
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x16b_qa_cache"


# =============================================================================
# Source parsing helpers
# =============================================================================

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
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_template_fn(src: str, name: str) -> Optional[str]:
    """Extract `template <...> ... name(...) { ... }` block verbatim (with comment stripper applied)."""
    clean = strip_comments(src)
    pat = re.compile(r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*[^{;]*\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = m.end() - 1  # regex ends with `name\s*\(`
        if paren < 0 or clean[paren] != "(":
            paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart : bend + 1]
    return None


def extract_kernel_fn(src: str, name: str) -> Optional[str]:
    """Extract a `__global__ ... name(...) { ... }` kernel block from comment-stripped source."""
    clean = strip_comments(src)
    pos = 0
    while True:
        m = re.search(r"\b" + re.escape(name) + r"\s*\(", clean[pos:])
        if not m:
            return None
        start_name = pos + m.start()
        paren = pos + m.end() - 1
        gpos = clean.rfind("__global__", 0, start_name)
        if gpos >= 0:
            between = clean[gpos:start_name]
            if "{" not in between and "}" not in between and ";" not in between:
                pclose = find_matching(clean, paren, "(", ")")
                if pclose > 0:
                    brace = clean.find("{", pclose + 1)
                    semi = clean.find(";", pclose + 1)
                    if brace >= 0 and (semi < 0 or brace < semi):
                        # Ensure no another '__global__' between brace and pclose? not needed
                        bend = find_matching(clean, brace, "{", "}")
                        if bend >= 0:
                            return clean[gpos : bend + 1]
        pos = start_name + 1


def extract_fn_by_name(src: str, name: str) -> Optional[str]:
    """Extract plain function definition `... name(...) { ... }` (non-template)."""
    clean = strip_comments(src)
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        # Must not be a call inside another function: check no `;` or `}` right after closing paren before `{`
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        # Find start of declaration line (walk back to previous ';' or '}' or newline after return type)
        prev_semi = clean.rfind(";", 0, m.start())
        prev_brace = clean.rfind("}", 0, m.start())
        start = max(prev_semi, prev_brace) + 1
        # If the function is inside a namespace, prev_brace might be namespace's '{'; handle by trimming to line start
        decl = clean[start : m.start()]
        if "template" in decl or "__global__" in decl:
            # template/global handled elsewhere; still okay to include template line
            pass
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[start : bend + 1]
    return None


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((tag + "\0" + code).encode("utf-8")).hexdigest()[:16]
    exe = _CACHE_DIR / f"{tag}_{h}"
    if exe.exists():
        return exe
    src_file = _CACHE_DIR / f"{tag}_{h}.cpp"
    src_file.write_text(code, encoding="utf-8")
    tmp_exe = _CACHE_DIR / f"{tag}_{h}.tmp.{os.getpid()}"
    r = subprocess.run(
        ["g++", "-std=c++20", "-O2", str(src_file), "-o", str(tmp_exe)],
        capture_output=True, text=True, timeout=60,
    )
    if r.returncode != 0:
        raise RuntimeError(f"g++ failed for {tag}:\n{r.stderr[:2000]}")
    tmp_exe.replace(exe)
    return exe


def sanitize_device_fn(src_fn: str) -> str:
    """Convert device template/helper source to host-compilable C++ for numerical oracle."""
    s = src_fn
    s = re.sub(r"\b__device__\b", "", s)
    s = re.sub(r"\b__forceinline__\b", "", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    # Strip `asm volatile(...);` statements (single-line or simple multi-line without nested ';')
    s = re.sub(r'asm\s+volatile\s*\((?:[^;]|"(?:[^"\\]|\\.)*")*\)\s*;', "", s)
    return s


# =============================================================================
# R1: U3 stream128 r2 lean 0-ULP Oracle vs legacy rN
# =============================================================================

HOST_ORACLE_HARNESS = r"""
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

struct uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        uint32_t ai = (a >> (8 * i)) & 0xFFu;
        uint32_t bi = (b >> (8 * i)) & 0xFFu;
        s += ai * bi;
    }
    return s;
}

__LEGACY_DP12__
__LEGACY_STREAM__
__LEAN_DP12__
__LEAN_STREAM__

template <int RowStride>
static int run_oracle_for_stride() {
    int fails = 0;
    for (int has1_i = 0; has1_i < 2; ++has1_i) {
        const bool has1 = (has1_i != 0);
        for (int seed = 0; seed < 64; ++seed) {
            std::mt19937 r(0x1234567u + (uint32_t)(seed * 7919 + RowStride * 131 + has1_i * 17));
            std::vector<uint4> wp(128 * 3 + 16);
            for (auto& v : wp) { v.x = r(); v.y = r(); v.z = r(); v.w = r(); }
            std::vector<uint32_t> sx(2 * RowStride + 64);
            for (auto& x : sx) { x = r(); }
            int xoff = (RowStride - 32 > 0) ? int(r() % uint32_t(RowStride - 31)) : 0;
            const uint32_t* wptr = reinterpret_cast<const uint32_t*>(wp.data());
            uint32_t la0 = 0, la1 = 0, la2 = 0, la3 = 0;
            const int rem = has1 ? 2 : 1;
            u3_stream128_u4_rN<2, RowStride, true>(
                reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, rem, la0, la1, la2, la3);
            uint32_t a0 = 0, a1 = 0;
            if (has1) {
                u3_stream128_u4_r2_lean<RowStride, true>(
                    reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<RowStride, false>(
                    reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, a0, a1);
            }
            if (a0 != la0 || a1 != la1 || (!has1 && (la2 != 0 || a1 != 0))) {
                std::printf("STREAM_MISMATCH stride=%d has1=%d seed=%d got=(%u,%u) ref=(%u,%u)\n",
                            RowStride, int(has1), seed, a0, a1, la0, la1);
                fails++;
            }
            // Direct dp12 comparison
            uint32_t w0 = r(), w1 = r(), w2 = r();
            uint32_t da0 = 0, da1 = 0, da2 = 0, da3 = 0;
            u3_dp12_u4_rN<2, RowStride, true>(w0, w1, w2, sx.data(), xoff, rem, da0, da1, da2, da3);
            uint32_t b0 = 0, b1 = 0;
            if (has1) {
                u3_dp12_u4_r2<RowStride, true>(w0, w1, w2, sx.data(), xoff, b0, b1);
            } else {
                u3_dp12_u4_r2<RowStride, false>(w0, w1, w2, sx.data(), xoff, b0, b1);
            }
            if (b0 != da0 || b1 != da1 || (!has1 && (da2 != 0 || b1 != 0))) {
                std::printf("DP12_MISMATCH stride=%d has1=%d seed=%d got=(%u,%u) ref=(%u,%u)\n",
                            RowStride, int(has1), seed, b0, b1, da0, da1);
                fails++;
            }
        }
    }
    return fails;
}

int main() {
    int fails = 0;
    fails += run_oracle_for_stride<260>();
    fails += run_oracle_for_stride<130>();
    if (fails == 0) std::printf("ORACLE_OK\n");
    return fails == 0 ? 0 : 1;
}
"""


def audit_r1_lean_helpers(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    dp12 = extract_template_fn(clean, "u3_dp12_u4_r2")
    stream = extract_template_fn(clean, "u3_stream128_u4_r2_lean")
    if dp12 is None:
        errs.append(("R1_LEAN_DP12_MISSING", "u3_dp12_u4_r2 template helper missing in imma_u4_experts.hip"))
    if stream is None:
        errs.append(("R1_LEAN_STREAM_MISSING", "u3_stream128_u4_r2_lean template helper missing in imma_u4_experts.hip"))

    if dp12 is not None:
        # Must have exactly two accumulator parameters a0, a1 (no a2/a3/unused2/unused3)
        if not (re.search(r"\buint32_t\s*&\s*a0\b", dp12) and re.search(r"\buint32_t\s*&\s*a1\b", dp12)):
            errs.append(("R1_LEAN_DP12_ACC_MISSING", "u3_dp12_u4_r2 must declare uint32_t& a0 and uint32_t& a1"))
        if re.search(r"\b(?:a2|a3|unused2|unused3)\b", dp12):
            errs.append(("R1_LEAN_DP12_EXTRA_ACC", "u3_dp12_u4_r2 must not take/use a2/a3/unused2/unused3"))
        # Must not take rem parameter / runtime `if (1 < rem)`
        if re.search(r"\brem\b", dp12) or re.search(r"if\s*\(\s*1\s*<\s*rem\s*\)", dp12):
            errs.append(("R1_LEAN_DP12_RUNTIME_REM", "u3_dp12_u4_r2 must not use runtime `rem`/`if (1 < rem)`"))
        # Must use compile-time template bool HAS1 (or equivalent if constexpr)
        if not re.search(r"template\s*<[^>]*\bbool\s+HAS1\b", dp12):
            errs.append(("R1_LEAN_DP12_NO_HAS1_TEMPLATE", "u3_dp12_u4_r2 must be templated on bool HAS1"))
        if not re.search(r"if\s+constexpr\s*\(\s*HAS1\s*\)", dp12):
            errs.append(("R1_LEAN_DP12_NO_IF_CONSTEXPR", "u3_dp12_u4_r2 must use `if constexpr (HAS1)` for static second row"))

    if stream is not None:
        # Must not contain loop `for (int c = 0; c < 4; ++c)` or loop-carried uint4 a,b
        if re.search(r"for\s*\(\s*int\s+c\s*=\s*0\s*;\s*c\s*<\s*4\s*;", stream):
            errs.append(("R1_LEAN_STREAM_HAS_C_LOOP", "u3_stream128_u4_r2_lean must be straight-line unrolled (no `for (int c=0; c<4; ++c)`)"))
        if re.search(r"uint4\s+a\s*=\s*wp\s*\[\s*0\s*\]\s*;", stream) and re.search(r"for\s*\(", stream):
            errs.append(("R1_LEAN_STREAM_LOOP_CARRIED_UINT4", "u3_stream128_u4_r2_lean must not hold loop-carried uint4 a,b across a for-loop"))
        # Must call u3_dp12_u4_r2 4 times
        calls = re.findall(r"\bu3_dp12_u4_r2\s*<[^>]*>\s*\(", stream)
        if len(calls) != 4:
            errs.append(("R1_LEAN_STREAM_DP12_CALLS_NE4", f"u3_stream128_u4_r2_lean must call u3_dp12_u4_r2 4 times, found {len(calls)}"))
        # Must have template RowStride and bool HAS1
        if not (re.search(r"template\s*<[^>]*\bint\s+RowStride\b", stream) and re.search(r"\bbool\s+HAS1\b", stream)):
            errs.append(("R1_LEAN_STREAM_TEMPLATE_PARAMS", "u3_stream128_u4_r2_lean must be templated on int RowStride, bool HAS1"))
    return errs


def run_r1_oracle(src: str) -> List[Tuple[str, str]]:
    errs = audit_r1_lean_helpers(src)
    if errs:
        return errs
    clean = strip_comments(src)
    leg_dp = extract_template_fn(clean, "u3_dp12_u4_rN")
    leg_st = extract_template_fn(clean, "u3_stream128_u4_rN")
    lean_dp = extract_template_fn(clean, "u3_dp12_u4_r2")
    lean_st = extract_template_fn(clean, "u3_stream128_u4_r2_lean")
    if not all([leg_dp, leg_st, lean_dp, lean_st]):
        return [("R1_EXTRACT_FAILED", "failed to extract legacy or lean U3 helpers")]

    code = (
        HOST_ORACLE_HARNESS
        .replace("__LEGACY_DP12__", sanitize_device_fn(leg_dp))
        .replace("__LEGACY_STREAM__", sanitize_device_fn(leg_st))
        .replace("__LEAN_DP12__", sanitize_device_fn(lean_dp))
        .replace("__LEAN_STREAM__", sanitize_device_fn(lean_st))
    )
    try:
        exe = compile_cached_cpp(code, "x16b_r1_oracle")
    except RuntimeError as e:
        return [("R1_ORACLE_COMPILE_ERROR", str(e)[:800])]
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        return [("R1_ORACLE_MISMATCH", f"rc={r.returncode} out={r.stdout[-800:]!r} err={r.stderr[:400]!r}")]
    return []


# =============================================================================
# R2: U3 GU and DOWN kernels use lean helper, no persistent off/tot_cnt asm, 0 shfl, SMEM <= 2500B
# =============================================================================

def _extract_shared_decls(kernel_body: str) -> List[str]:
    """Extract all `__shared__ ...;` declarations from kernel body (balanced braces)."""
    decls: List[str] = []
    clean = strip_comments(kernel_body)
    pos = 0
    while True:
        idx = clean.find("__shared__", pos)
        if idx < 0:
            break
        # Scan from idx+len to ';' at brace depth 0
        i = idx + len("__shared__")
        depth = 0
        n = len(clean)
        while i < n:
            c = clean[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i < n:
            decls.append(clean[idx : i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def _audit_kernel_r2(
    src: str,
    kernel_name: str,
    label: str,
    k_half_stride: int,
    forbid_vars: Sequence[str],
    smem_limit: int = 2500,
) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    fn = extract_kernel_fn(clean, kernel_name)
    if fn is None:
        return [(f"R2_{label}_KERNEL_MISSING", f"{kernel_name} not found in imma_u4_experts.hip")]

    # 1) Must call u3_stream128_u4_r2_lean and must NOT call legacy u3_stream128_u4_rN
    if not re.search(r"\bu3_stream128_u4_r2_lean\s*<", fn):
        errs.append((f"R2_{label}_NOT_USING_LEAN_HELPER", f"{kernel_name} must call u3_stream128_u4_r2_lean"))
    if re.search(r"\bu3_stream128_u4_rN\b", fn):
        errs.append((f"R2_{label}_STILL_USING_LEGACY_HELPER", f"{kernel_name} still calls legacy u3_stream128_u4_rN"))

    # 2) Forbidden residual 4-acc variables
    for var in forbid_vars:
        if re.search(r"\b" + re.escape(var) + r"\b", fn):
            errs.append((f"R2_{label}_FORBIDDEN_VAR_{var}", f"{kernel_name} still declares/uses `{var}`"))

    # 3) No persistent `asm volatile("" : "+R"(tot_cnt/off)` pinning
    if re.search(r'"\+R"\s*\(\s*tot_cnt\s*\)', fn):
        errs.append((f"R2_{label}_TOT_CNT_PINNED", f"{kernel_name} still pins `tot_cnt` via asm \"+R\""))
    if re.search(r'"\+R"\s*\(\s*off\s*\)', fn):
        errs.append((f"R2_{label}_OFF_PINNED", f"{kernel_name} still pins `off` via asm \"+R\""))

    # 4) 0 __shfl
    if re.search(r"\b__shfl", fn):
        errs.append((f"R2_{label}_SHFL_FOUND", f"{kernel_name} must be strictly 0-shfl"))

    # 5) Compile raw SMEM declarations and check sizeof sum <= smem_limit
    decls = _extract_shared_decls(fn)
    if not decls:
        errs.append((f"R2_{label}_NO_SHARED_DECLS", f"{kernel_name} has no __shared__ declarations to audit"))
    else:
        prelude = (
            "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
            "constexpr int R = 8;\n"
            "constexpr int kSubR = 2;\n"
            "constexpr int kMaxSlots = 64;\n"
            f"constexpr int kHalfStride = {k_half_stride};\n"
        )
        body_lines = []
        var_names = []
        for idx, d in enumerate(decls):
            d2 = re.sub(r"^__shared__\s*", "", d)
            d2 = re.sub(r"\b(?:volatile|__shared__)\b", "", d2)
            # Assign unique variable name for sizeof measurement
            if d2.rstrip().endswith(";"):
                d2 = d2.rstrip()[:-1]
            # Extract declared identifier name at the end (support scalar, union/struct var, or array)
            m_arr = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+$", d2)
            m_name = m_arr if m_arr else re.search(r"([A-Za-z_]\w*)\s*$", d2)
            vname = m_name.group(1) if m_name else f"v{idx}"
            var_names.append(vname)
            body_lines.append(f"    {d2};")
        # Note: in kernel code `s_park` is a union type or anonymous struct declaration; handle both
        # If decl is like `union { ... } sm;`, d2 = `union { ... } sm`.
        # If decl is `uint32_t foo[4];`, d2 = `uint32_t foo[4]`.
        sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
        code = (
            prelude
            + "int main() {\n"
            + "\n".join(body_lines)
            + f"\n    std::printf(\"SMEM=%zu\\n\", static_cast<size_t>({sum_expr}));\n"
            + "    return 0;\n}\n"
        )
        try:
            exe = compile_cached_cpp(code, f"x16b_smem_{label.lower()}")
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            m = re.search(r"SMEM=(\d+)", r.stdout)
            if r.returncode != 0 or not m:
                errs.append((f"R2_{label}_SMEM_MEASURE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"))
            else:
                sz = int(m.group(1))
                if sz > smem_limit:
                    errs.append((f"R2_{label}_SMEM_EXCEEDS_BUDGET", f"raw SMEM {sz} B > {smem_limit} B budget"))
        except RuntimeError as e:
            errs.append((f"R2_{label}_SMEM_COMPILE_ERROR", str(e)[:600]))
    return errs


def audit_r2_gu_down_lean(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    errs += _audit_kernel_r2(
        src,
        "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel",
        "GU",
        k_half_stride=260,
        forbid_vars=("unused2", "unused3"),
    )
    errs += _audit_kernel_r2(
        src,
        "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        "DOWN",
        k_half_stride=130,
        forbid_vars=("d2", "d3"),
    )
    return errs


# =============================================================================
# R3: HERD_MUSA_U3_SPLIT_SH default 1 & fail-closed CCT
# =============================================================================

def _find_balanced_end(s: str, start: int, open_ch: str, close_ch: str) -> int:
    return find_matching(s, start, open_ch, close_ch)


def _extract_r3_statement_span(src: str, pos: int) -> Optional[Tuple[int, int]]:
    """Given position inside HERD_MUSA_U3_SPLIT_SH statement, return (start, end_exclusive) covering the full
    variable declaration statement (including lambda body and trailing `();`)."""
    # Walk backwards to find the declaration keyword/start of line statement before pos
    # First locate `split_sh` identifier before pos if present
    prefix = src[:pos]
    decl = prefix.rfind("split_sh")
    if decl >= 0:
        # find line start before decl
        ls = src.rfind("\n", 0, decl) + 1
        # ensure there's no ';' between ls and decl
        if ";" in src[ls:decl]:
            ls = src.rfind(";", 0, decl) + 1
        # find '=' after decl
        eq = src.find("=", decl)
        if eq < 0:
            return None
        # Walk from eq+1 to terminating ';' at depth 0, respecting strings/chars and brackets
        i = eq + 1
        n = len(src)
        depth = 0
        while i < n:
            c = src[i]
            if c == '"' or c == "'":
                q = c
                i += 1
                while i < n:
                    if src[i] == "\\":
                        i += 2
                        continue
                    if src[i] == q:
                        i += 1
                        break
                    i += 1
                continue
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth = max(0, depth - 1)
            elif c == ";" and depth == 0:
                return (ls, i + 1)
            i += 1
    return None


def _extract_enclosing_fn(src: str, pos: int) -> Optional[Tuple[str, str]]:
    """Find the enclosing function definition containing `pos`; return (name, full_src)."""
    clean = strip_comments(src)
    # Find all function definitions `... name(...) { ... }`
    pat = re.compile(r"\b(?:static\s+)?(?:inline\s+)?(?:constexpr\s+)?(?:noexcept\s+)?(?:int|bool|void)\s+([A-Za-z_]\w*)\s*\([^)]*\)[^{;]*\{")
    for m in pat.finditer(clean):
        brace = m.end() - 1
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        if m.start() <= pos <= bend:
            return (m.group(1), clean[m.start() : bend + 1])
    return None


def _extract_split_sh_parser(src: str) -> Optional[Tuple[str, str]]:
    """Return (kind, cpp_code) where cpp_code defines `static inline int _qa_parse()`."""
    clean = strip_comments(src)
    pos = clean.find("HERD_MUSA_U3_SPLIT_SH")
    if pos < 0:
        return None
    # 1) Try lambda assigned to split_sh_mode / split_sh in launch function or whole file
    prefix = clean[:pos]
    decl = prefix.rfind("split_sh")
    if decl >= 0:
        eq = clean.find("=", decl)
        if 0 <= eq < pos:
            rhs_start = eq + 1
            while rhs_start < pos and clean[rhs_start].isspace():
                rhs_start += 1
            if rhs_start < pos and clean[rhs_start] == "[":
                # Lambda: find capture `[...]`, optional params `(...)`, optional specifiers, then `{...}`
                cap_end = find_matching(clean, rhs_start, "[", "]")
                if cap_end < 0:
                    return None
                i = cap_end + 1
                while i < pos and clean[i].isspace():
                    i += 1
                if i < pos and clean[i] == "(":
                    p_end = find_matching(clean, i, "(", ")")
                    if p_end < 0:
                        return None
                    i = p_end + 1
                brace = clean.find("{", i, pos + 1)
                if brace < 0:
                    return None
                bend = find_matching(clean, brace, "{", "}")
                if bend < 0:
                    return None
                header = clean[rhs_start : brace].strip()
                body = clean[brace : bend + 1]
                code = (
                    "static inline int _qa_parse() {\n"
                    f"    auto _lam = {header} {body};\n"
                    "    return _lam();\n"
                    "}\n"
                )
                return ("lambda", code)
            # Else RHS is a call/expression up to ';'
            semi = clean.find(";", rhs_start)
            if semi > pos:
                expr = clean[rhs_start:semi].strip()
                # If expression calls a helper function defined in clean, include its definition too
                helper_defs = ""
                m_call = re.match(r"([A-Za-z_]\w*)\s*\(", expr)
                if m_call:
                    hname = m_call.group(1)
                    hfn = extract_fn_by_name(clean, hname)
                    if hfn is not None:
                        helper_defs = hfn + "\n"
                code = helper_defs + f"static inline int _qa_parse() {{ return {expr}; }}\n"
                return ("expr", code)
    # 2) Fallback: HERD_MUSA_U3_SPLIT_SH inside a standalone helper function
    enc = _extract_enclosing_fn(clean, pos)
    if enc is not None:
        hname, hsrc = enc
        code = hsrc + f"\nstatic inline int _qa_parse() {{ return {hname}(); }}\n"
        return ("helper", code)
    return None


def audit_r3_split_sh_default_and_cct(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    parsed = _extract_split_sh_parser(src)
    if parsed is None:
        return [("R3_SPLIT_SH_PARSER_NOT_FOUND", "could not locate HERD_MUSA_U3_SPLIT_SH parser in imma_launch_u3_moe_dedup_rN")]

    kind, code_fn = parsed
    # Also verify static default in source: lambda must return 1 on unset/empty via CCT below anyway.
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n#include <cstring>\n"
        + code_fn
        + '\nint main() { std::printf("VAL=%d\\n", _qa_parse()); return 0; }\n'
    )
    try:
        exe = compile_cached_cpp(code, "x16b_r3_split_sh")
    except RuntimeError as e:
        return [("R3_SPLIT_SH_COMPILE_ERROR", str(e)[:800])]

    matrix = [
        ("unset", None, 0),
        ("empty", "", 0),
        ("mode0", "0", 0),
        ("mode1", "1", 1),
        ("mode2", "2", 2),
        ("mode3", "3", 3),
        ("bad_4", "4", None),
        ("bad_neg1", "-1", None),
        ("bad_abc", "abc", None),
        ("bad_01", "01", None),
        ("bad_space", "1 ", None),
    ]
    for label, val, exp in matrix:
        env = dict(os.environ)
        env.pop("HERD_MUSA_U3_SPLIT_SH", None)
        if val is not None:
            env["HERD_MUSA_U3_SPLIT_SH"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=15)
        if exp is None:
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
            if r.returncode == 0 or not aborted:
                errs.append(("R3_SPLIT_SH_INVALID_ACCEPTED", f"{label} ({val!r}) did not abort (rc={r.returncode} out={r.stdout!r})"))
            elif not r.stderr.strip():
                errs.append(("R3_SPLIT_SH_INVALID_SILENT", f"{label} ({val!r}) aborted without stderr"))
        else:
            if r.returncode != 0 or f"VAL={exp}" not in r.stdout:
                errs.append((
                    "R3_SPLIT_SH_DEFAULT_MISMATCH",
                    f"{label} ({val!r}) expected VAL={exp}, got rc={r.returncode} out={r.stdout!r} err={r.stderr[:200]!r}",
                ))
    return errs


# =============================================================================
# R4: 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(src: str) -> List[str]:
    fails: List[str] = []
    src = strip_comments(src)

    def expect(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: reintroduce `for (int c = 0; c < 4; ++c)` loop inside u3_stream128_u4_r2_lean
    lean_st = extract_template_fn(strip_comments(src), "u3_stream128_u4_r2_lean")
    assert lean_st is not None, "live lean stream helper missing; cannot apply M01"
    mut_st = lean_st.replace("const uint4 b = wp[stride];", "const uint4 b = wp[stride];\n#pragma unroll 1\n    for (int c = 0; c < 4; ++c) { (void)c; }", 1)
    if mut_st == lean_st:
        # fallback: inject before return statement or opening brace
        br = lean_st.find("{")
        mut_st = lean_st[:br + 1] + "\n#pragma unroll 1\n    for (int c = 0; c < 4; ++c) { (void)c; }" + lean_st[br + 1:]
    assert mut_st != lean_st, "M01 failed to apply"
    m01 = src.replace(lean_st, mut_st, 1)
    assert m01 != src, "M01 source replace failed"
    expect("M01_REINTRODUCE_C_LOOP", audit_r1_lean_helpers(m01), "R1_LEAN_STREAM_HAS_C_LOOP")

    # M02: reintroduce unused2/unused3 in GU kernel
    gu_fn = extract_kernel_fn(strip_comments(src), "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel")
    assert gu_fn is not None, "live GU kernel missing; cannot apply M02"
    br = gu_fn.find("{")
    gu_mut = gu_fn[:br + 1] + "\n    uint32_t unused2 = 0u, unused3 = 0u;" + gu_fn[br + 1:]
    m02 = src.replace(gu_fn, gu_mut, 1)
    assert m02 != src, "M02 failed to apply"
    expect("M02_GU_UNUSED2_UNUSED3", audit_r2_gu_down_lean(m02), "R2_GU_FORBIDDEN_VAR_unused2")

    # M03: inject runtime `if (1 < rem)` into u3_dp12_u4_r2
    lean_dp = extract_template_fn(strip_comments(src), "u3_dp12_u4_r2")
    assert lean_dp is not None, "live lean dp12 helper missing; cannot apply M03"
    # Surgical mutation 1: append a runtime `if (1 < rem)` block right after opening brace
    br2 = lean_dp.find("{")
    dp_body_mut = lean_dp[:br2 + 1] + "\n    int rem = 2; if (1 < rem) { /* runtime rem */ }" + lean_dp[br2 + 1:]
    assert dp_body_mut != lean_dp, "M03 failed to apply"
    m03 = src.replace(lean_dp, dp_body_mut, 1)
    assert m03 != src, "M03 source replace failed"
    expect("M03_RUNTIME_REM", audit_r1_lean_helpers(m03), "R1_LEAN_DP12")

    # M04: swap __dp4a order in u3_dp12_u4_r2 first dp2 args (behavioral mutant caught by oracle)
    dp_body_swap = re.sub(
        r"dp2\s*\(\s*w0\s*&\s*0x07070707u\s*,\s*\(w0\s*>>\s*3\)\s*&\s*0x07070707u\s*,\s*0\s*\)\s*;",
        "dp2((w0 >> 3) & 0x07070707u, w0 & 0x07070707u, 0);",
        lean_dp, count=1,
    )
    if dp_body_swap == lean_dp:
        dp_body_swap = lean_dp.replace("w0 & 0x07070707u", "(w0 >> 3) & 0x07070707u", 1)
    assert dp_body_swap != lean_dp, "M04 failed to apply"
    m04 = src.replace(lean_dp, dp_body_swap, 1)
    assert m04 != src, "M04 source replace failed"
    expect("M04_DP4A_ORDER_SWAPPED", run_r1_oracle(m04), "R1_ORACLE_MISMATCH")

    # M05: GU kernel reverts to calling legacy u3_stream128_u4_rN
    assert "u3_stream128_u4_r2_lean" in gu_fn, "live GU kernel not yet using lean helper"
    gu_old = re.sub(r"u3_stream128_u4_r2_lean\s*<[^>]*>", "u3_stream128_u4_rN<2, kHalfStride>", gu_fn, count=1)
    assert gu_old != gu_fn, "M05 failed to apply"
    m05 = src.replace(gu_fn, gu_old, 1)
    assert m05 != src, "M05 source replace failed"
    expect("M05_GU_LEGACY_HELPER", audit_r2_gu_down_lean(m05), "R2_GU_STILL_USING_LEGACY_HELPER")

    # M06: DOWN kernel reverts to calling legacy u3_stream128_u4_rN
    dn_fn = extract_kernel_fn(strip_comments(src), "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    assert dn_fn is not None, "live DOWN kernel missing"
    assert "u3_stream128_u4_r2_lean" in dn_fn, "live DOWN kernel not yet using lean helper"
    dn_old = re.sub(r"u3_stream128_u4_r2_lean\s*<[^>]*>", "u3_stream128_u4_rN<2, 130>", dn_fn, count=1)
    assert dn_old != dn_fn, "M06 failed to apply"
    m06 = src.replace(dn_fn, dn_old, 1)
    assert m06 != src, "M06 source replace failed"
    expect("M06_DOWN_LEGACY_HELPER", audit_r2_gu_down_lean(m06), "R2_DOWN_STILL_USING_LEGACY_HELPER")

    # M07: introduce __shfl_xor_sync in GU kernel
    br_gu = gu_fn.find("{")
    gu_shfl = gu_fn[:br_gu + 1] + "\n    if (tid == 0) { float _x = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_x; }" + gu_fn[br_gu + 1:]
    m07 = src.replace(gu_fn, gu_shfl, 1)
    assert m07 != src, "M07 failed to apply"
    expect("M07_GU_SHFL", audit_r2_gu_down_lean(m07), "R2_GU_SHFL_FOUND")

    # M08: regress HERD_MUSA_U3_SPLIT_SH default from 0 back to 1 (Wave X37-C)
    r3_pos = src.find("HERD_MUSA_U3_SPLIT_SH")
    assert r3_pos >= 0, "HERD_MUSA_U3_SPLIT_SH missing"
    span = _extract_r3_statement_span(src, r3_pos)
    assert span is not None, "M08 split_sh statement span not found"
    sp_s, sp_e = span
    r3_stmt = src[sp_s:sp_e]
    r3_mut1 = re.sub(r"\breturn\s+0\b", "return 1", r3_stmt, count=1)
    if r3_mut1 == r3_stmt:
        r3_mut1 = re.sub(r":\s*0\s*;", ": 1;", r3_stmt, count=1)
    if r3_mut1 == r3_stmt:
        r3_mut1 = re.sub(r":\s*0\s*\)", ": 1)", r3_stmt, count=1)
    assert r3_mut1 != r3_stmt, f"M08 failed to mutate parser statement: {r3_stmt!r}"
    m08 = src[:sp_s] + r3_mut1 + src[sp_e:]
    assert m08 != src, "M08 source replace failed"
    expect("M08_SPLIT_SH_DEFAULT_ONE", audit_r3_split_sh_default_and_cct(m08), "R3_SPLIT_SH_DEFAULT_MISMATCH")

    # M09: accept invalid "4" in HERD_MUSA_U3_SPLIT_SH
    r3_mut4 = re.sub(r"<=\s*'3'", "<= '9'", r3_stmt, count=1)
    if r3_mut4 == r3_stmt:
        r3_mut4 = re.sub(r"==\s*'3'", "(v[0] == '3' || v[0] == '4')", r3_stmt, count=1)
    if r3_mut4 == r3_stmt:
        # Fallback: inject early accept for "4" right after getenv("HERD_MUSA_U3_SPLIT_SH");
        r3_mut4 = r3_stmt.replace(
            'std::getenv("HERD_MUSA_U3_SPLIT_SH");',
            'std::getenv("HERD_MUSA_U3_SPLIT_SH"); if (v && std::strcmp(v, "4") == 0) return 3;',
            1,
        )
    assert r3_mut4 != r3_stmt, "M09 failed to mutate parser statement"
    m09 = src[:sp_s] + r3_mut4 + src[sp_e:]
    assert m09 != src, "M09 source replace failed"
    expect("M09_SPLIT_SH_INVALID_ACCEPTED", audit_r3_split_sh_default_and_cct(m09), "R3_SPLIT_SH_INVALID_ACCEPTED")

    # M10: remove std::abort() from invalid HERD_MUSA_U3_SPLIT_SH branch
    r3_noabort = r3_stmt.replace("std::abort();", "return 1;")
    if r3_noabort == r3_stmt:
        r3_noabort = re.sub(r"\babort\s*\(\s*\)\s*;", "return 1;", r3_stmt)
    if r3_noabort == r3_stmt:
        r3_noabort = re.sub(r"\bstd::abort\s*\(\s*\)\s*;", "return 1;", r3_stmt)
    assert r3_noabort != r3_stmt, f"M10 failed to mutate parser statement (no abort found): {r3_stmt!r}"
    m10 = src[:sp_s] + r3_noabort + src[sp_e:]
    assert m10 != src, "M10 source replace failed"
    expect("M10_SPLIT_SH_NO_ABORT", audit_r3_split_sh_default_and_cct(m10), "R3_SPLIT_SH_INVALID_ACCEPTED")

    # M11: re-inject persistent `asm volatile("" : "+R"(tot_cnt));` in GU kernel (inside body after declarations)
    m11_anchor = "const volatile auto& pk = s_park.rt;"
    if m11_anchor in gu_fn:
        gu_tc = gu_fn.replace(m11_anchor, m11_anchor + '\n    asm volatile("" : "+R"(tot_cnt) :: "memory");', 1)
    else:
        gu_tc = gu_fn[:br_gu + 1] + '\n    asm volatile("" : "+R"(tot_cnt) :: "memory");' + gu_fn[br_gu + 1:]
    m11 = src.replace(gu_fn, gu_tc, 1)
    assert m11 != src, "M11 failed to apply"
    expect("M11_GU_TOT_CNT_PINNED", audit_r2_gu_down_lean(m11), "R2_GU_TOT_CNT_PINNED")

    # M12: bloat GU raw SMEM beyond 2500 B with extra __shared__ array (insert after first __shared__ decl)
    sh_pos = gu_fn.find("__shared__")
    assert sh_pos >= 0, "M12 GU has no __shared__ decl to anchor insertion"
    gu_bloat = gu_fn[:sh_pos] + "__shared__ uint32_t s_bloat[256];\n    " + gu_fn[sh_pos:]
    m12 = src.replace(gu_fn, gu_bloat, 1)
    assert m12 != src, "M12 failed to apply"
    expect("M12_GU_SMEM_BLOAT", audit_r2_gu_down_lean(m12), "R2_GU_SMEM_EXCEEDS_BUDGET")

    return fails


class TestWaveX16bU3MoeVgpr64(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = U4_HIP.read_text(encoding="utf-8")

    def test_r1_u3_stream128_r2_lean_0ulp_oracle(self) -> None:
        errs = run_r1_oracle(self.src)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_u3_gu_and_down_lean_spark_0shfl(self) -> None:
        errs = audit_r2_gu_down_lean(self.src)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_u3_split_sh_default1_failclosed_cct(self) -> None:
        errs = audit_r3_split_sh_default_and_cct(self.src)
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        pre = run_r1_oracle(self.src) + audit_r2_gu_down_lean(self.src) + audit_r3_split_sh_default_and_cct(self.src)
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_12_mutants(self.src)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
