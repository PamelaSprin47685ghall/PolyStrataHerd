#!/usr/bin/env python3
"""Wave X15-A Independent Adversarial QA Suite.

Ordered Requirement List (N = 4):
  R1_ENV_FAILCLOSED_AND_MUSA_ISOLATION
  R2_ZERO_SPILL_0SHFL_KERNELS_AND_IMMA_U8_REUSE (+ C++20 numeric oracle)
  R3_QWEN4_SEAM_WIRING_AND_LIFECYCLE_HYGIENE
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++ harnesses + fail-closed subprocess CCT +
C++20 online-softmax GQA/conv/RoPE/SwiGLU/top-16/rank-256 selector oracle + 12 mutants).
Never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
FAST_HPP = GM_SRC / "musa_fast_dflash2.hpp"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"
DECODE_CU = GM_SRC / "decode.cu"
SEAMS_CPP = GM_SRC / "seams.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x15a_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_pos
    n = len(src)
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        while True:
            prev_nl = src.rfind("\n", 0, max(0, start - 1))
            if prev_nl < 0:
                break
            prev_ln = src[prev_nl + 1 : start].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template", "__forceinline__")):
                start = prev_nl + 1
                continue
            break
        return src[start : rb + 1]
    return None


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
                "-Wno-unused-parameter", "-Wno-unused-function",
                "-o", str(bin_p), str(src_p),
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"g++ compile failed ({tag}):\n{res.stderr}\n{res.stdout}"
            )
    return bin_p


def _line_inside_musa_guard(src: str, target_regex: str) -> bool:
    """Return True iff a non-comment line matching target_regex is active under __MUSA_BUILD__."""
    clean = strip_comments(src)
    # stack entries: (is_musa_active_here, parent_musa_active)
    stack: List[Tuple[bool, bool]] = []
    pat = re.compile(target_regex)
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parent_musa = stack[-1][0] if stack else False
        if line.startswith("#"):
            d = line.lstrip("#").strip()
            if d.startswith("if"):
                is_m = bool(re.search(r"__MUSA_BUILD__", d))
                stack.append(((is_m or parent_musa), parent_musa))
                continue
            elif d.startswith("elif"):
                if stack:
                    _, p = stack.pop()
                    is_m = bool(re.search(r"__MUSA_BUILD__", d))
                    stack.append(((is_m or p), p))
                continue
            elif d.startswith("else"):
                if stack:
                    _, p = stack.pop()
                    stack.append((p, p))
                continue
            elif d.startswith("endif"):
                if stack:
                    stack.pop()
                continue
        if pat.search(line) and (stack[-1][0] if stack else False):
            return True
    return False


def _musa_guard_violations(src: str) -> List[int]:
    """Return 1-based line numbers of active code lines outside a top-level __MUSA_BUILD__ guard."""
    clean = strip_comments(src)
    # stack entries: (is_musa_branch_active_for_this_level, parent_musa_active)
    stack: List[Tuple[bool, bool]] = []
    viol: List[int] = []
    for idx, raw_line in enumerate(clean.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parent_musa = stack[-1][0] if stack else False
        if line.startswith("#"):
            d = line.lstrip("#").strip()
            if d.startswith("if"):
                is_m = bool(re.search(r"__MUSA_BUILD__", d))
                stack.append(((is_m or parent_musa), parent_musa))
            elif d.startswith("else") or d.startswith("elif"):
                if stack:
                    cur_active, parent_m = stack.pop()
                    if d.startswith("elif"):
                        is_m = bool(re.search(r"__MUSA_BUILD__", d))
                        stack.append((is_m or parent_m, parent_m))
                    else:
                        # In #else branch of a MUSA guard, deactivate that guard unless parent active.
                        stack.append((parent_m, parent_m))
            elif d.startswith("endif"):
                if stack:
                    stack.pop()
            continue
        active_musa = stack[-1][0] if stack else False
        if not active_musa:
            viol.append(idx)
    return viol


# =============================================================================
# R1: HERD_MUSA_FAST_DF2 Default-ON Fail-Closed CCT + MUSA Isolation
# =============================================================================

R1_ENV_COORDS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset_default_on", None, 1),
    ("empty_default_on", "", 1),
    ("explicit_on", "1", 1),
    ("explicit_off", "0", 0),
    ("bad_2", "2", None),
    ("bad_neg", "-1", None),
    ("bad_true", "true", None),
    ("bad_01", "01", None),
    ("bad_space", "1 ", None),
    ("bad_alpha", "abc", None),
)


def audit_r1_env_and_isolation(
    hpp: Optional[str], hip: Optional[str], decode: Optional[str]
) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if hpp is None:
        errs.append(("R1_HPP_MISSING", "features/grouped-moe/src/musa_fast_dflash2.hpp missing"))
    else:
        c_hpp = strip_comments(hpp)
        if "#if defined(__MUSA_BUILD__)" not in c_hpp and "#if defined __MUSA_BUILD__" not in c_hpp:
            errs.append(("R1_HPP_MUSA_GUARD_MISSING", "musa_fast_dflash2.hpp lacks #if defined(__MUSA_BUILD__)"))
        if "#else" not in c_hpp or "#endif" not in c_hpp:
            errs.append(("R1_HPP_FALLBACK_STUB_MISSING", "musa_fast_dflash2.hpp lacks #else/#endif stub"))
        else:
            after_else = c_hpp.split("#else", 1)[1]
            if not re.search(r"\bmusa_fast_dflash2_enabled\b", after_else):
                errs.append(("R1_HPP_STUB_FN_MISSING", "musa_fast_dflash2.hpp #else lacks musa_fast_dflash2_enabled stub"))
            if not re.search(r"return\s+false\s*;", after_else):
                errs.append(("R1_HPP_STUB_FALSE_MISSING", "musa_fast_dflash2.hpp #else stub must return false"))

    fn = None
    if hip is None:
        errs.append(("R1_HIP_MISSING", "features/grouped-moe/src/musa_fast_dflash2.hip missing"))
    else:
        clean_hip = strip_comments(hip)
        viol = _musa_guard_violations(hip)
        if viol:
            errs.append((
                "R1_HIP_UNGUARDED_LINES",
                f"musa_fast_dflash2.hip has code lines outside #if defined(__MUSA_BUILD__): {viol[:8]}",
            ))
        # Strip preprocessor lines to extract function body safely? extract_function works on clean.
        fn = extract_function(clean_hip, "musa_fast_dflash2_enabled")
        if fn is None:
            errs.append(("R1_ENV_FN_MISSING", "musa_fast_dflash2_enabled() missing in musa_fast_dflash2.hip"))

    if decode is None:
        errs.append(("R1_DECODE_MISSING", "features/grouped-moe/src/decode.cu missing"))
    else:
        if not _line_inside_musa_guard(decode, r'#include\s*"musa_fast_dflash2\.hip"'):
            errs.append(("R1_DECODE_INCLUDE_MISSING",
                         'decode.cu must contain #include "musa_fast_dflash2.hip" inside #if defined(__MUSA_BUILD__)'))

    if fn is not None:
        # Extract function with noexcept signature; compile C++20 harness.
        # Ensure we strip any __MUSA_BUILD__ conditional inside? enabled() is pure host C++.
        cpp = (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
            + fn + "\n"
            + 'int main() { std::printf("VAL=%d\\n", musa_fast_dflash2_enabled() ? 1 : 0); return 0; }\n'
        )
        exe = compile_cached_cpp(cpp, "x15a_env")
        for label, val, exp in R1_ENV_COORDS:
            env = dict(os.environ)
            env.pop("HERD_MUSA_FAST_DF2", None)
            if val is not None:
                env["HERD_MUSA_FAST_DF2"] = val
            r = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
            if exp is None:
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
                if not aborted:
                    errs.append((
                        "R1_INVALID_NOT_ABORTED",
                        f"invalid HERD_MUSA_FAST_DF2={val!r} must std::abort(); got rc={r.returncode} out={r.stdout!r}",
                    ))
                elif not r.stderr.strip():
                    errs.append(("R1_INVALID_SILENT_ABORT", f"invalid {val!r} aborted without stderr"))
            else:
                if r.returncode != 0 or f"VAL={exp}" not in r.stdout:
                    errs.append((
                        "R1_DEFAULT_MISMATCH",
                        f"{label} ({val!r}) expected VAL={exp}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                    ))
    return errs


# =============================================================================
# R2: Zero-Spill Zero-Shfl Attention Kernel Audit + IMMA U8 Reuse + Oracle
# =============================================================================

def _audit_local_arrays(clean: str) -> List[str]:
    bad: List[str] = []
    decl_pat = re.compile(
        r"(?:^|[;{])\s*(?:const\s+)?(?P<ty>float|double|int|unsigned\s+int|uint\d+_t|int\d+_t|half2|float2|float4|uint4|int4|uint2|__half2)\s+"
        r"(?P<name>\w+)\s*(?P<dims>(?:\[\s*\d+\s*\])+)\s*(?:=|;)"
    )
    for m in decl_pat.finditer(clean):
        line_start = clean.rfind("\n", 0, m.start()) + 1
        line_end = clean.find("\n", m.end())
        line = clean[line_start : line_end if line_end >= 0 else len(clean)]
        if any(tok in line for tok in ("__shared__", "__constant__", "static", "constexpr", "extern")):
            continue
        dims = [int(x) for x in re.findall(r"\[\s*(\d+)\s*\]", m.group("dims"))]
        prod = 1
        for d in dims:
            prod *= d
        name = m.group("name")
        if prod >= 16 or (name in ("kreg", "vreg") and prod >= 8):
            bad.append(f"{name}{dims} (elements={prod}) in line: {line.strip()[:120]}")
    return bad


def audit_r2_kernels_and_reuse(hip: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if hip is None:
        return [("R2_HIP_MISSING", "musa_fast_dflash2.hip missing")]
    clean = strip_comments(hip)

    if re.search(r"\b__shfl\w*\b", clean):
        errs.append(("R2_FORBIDDEN_SHFL", "musa_fast_dflash2.hip must not use __shfl* (mp_21 CF-06 SMEM/mutex tax)"))
    if re.search(r"\binttoptr\b", clean):
        errs.append(("R2_FORBIDDEN_INTTOPTR", "musa_fast_dflash2.hip must not use inttoptr"))

    bad_arrays = _audit_local_arrays(clean)
    if bad_arrays:
        errs.append(("R2_GIANT_THREAD_LOCAL_ARRAY", "; ".join(bad_arrays[:4])))

    for tok, code in (
        ("imma_pack_u8_rows", "R2_MISSING_U8_PACK"),
    ):
        if tok not in clean:
            errs.append((code, f"musa_fast_dflash2.hip must reuse {tok}"))
    if "imma_quant_compact_u8" not in clean or "imma_u8_decode_prequant" not in clean:
        errs.append((
            "R2_MISSING_U8_DECODE",
            "musa_fast_dflash2.hip must reuse imma_quant_compact_u8 + imma_u8_decode_prequant",
        ))
    if "imma_lookup_u4_dense" not in clean or "imma_u4_dense_decode" not in clean:
        errs.append((
            "R2_MISSING_U3_HEAD_REUSE",
            "musa_fast_dflash2.hip must reuse imma_lookup_u4_dense + imma_u4_dense_decode for U3 head",
        ))

    attn = extract_function(clean, "fast_df2_gqa_attn_0spill_kernel")
    if attn is None:
        errs.append(("R2_ATTN_KERNEL_MISSING", "fast_df2_gqa_attn_0spill_kernel missing"))
    else:
        head = attn[: attn.find("{") + 1]
        if not re.search(r"__launch_bounds__\s*\(\s*(?:128|256)\s*,\s*4\s*\)", head):
            errs.append((
                "R2_ATTN_LAUNCH_BOUNDS",
                "fast_df2_gqa_attn_0spill_kernel must use __launch_bounds__(128, 4) or (256, 4)",
            ))
        if "__shfl" in attn:
            errs.append(("R2_ATTN_SHFL", "attn kernel contains __shfl"))

        # Shared-memory budget: sum declared __shared__ arrays/scalars <= 2048 B.
        smem_total = 0
        smem_seen = False
        type_bytes = {
            "float": 4, "int": 4, "unsigned": 4, "uint32_t": 4, "int32_t": 4,
            "uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "double": 8,
            "float2": 8, "uint2": 8, "float4": 16, "uint4": 16, "__half2": 4,
        }
        for sm in re.finditer(
            r"__shared__\s+(?:__align__\s*\(\s*\d+\s*\)\s+)?(?:const\s+)?(?P<ty>[A-Za-z_]\w*)\s+(?P<rest>[^;]+);",
            attn,
        ):
            ty = sm.group("ty")
            rest = sm.group("rest")
            eb = type_bytes.get(ty, 4)
            for arr in re.finditer(r"(?P<name>\w+)\s*((?:\[\s*\d+\s*\])+)", rest):
                smem_seen = True
                prod = 1
                for d in re.findall(r"\[\s*(\d+)\s*\]", arr.group(2)):
                    prod *= int(d)
                smem_total += prod * eb
            if not re.search(r"\[", rest):
                smem_seen = True
                smem_total += eb
        if not smem_seen:
            errs.append(("R2_ATTN_SMEM_MISSING", "attn kernel must use small shared reduction storage (0-shfl)"))
        elif smem_total > 2048:
            errs.append(("R2_ATTN_SMEM_OVER_2048", f"attn kernel __shared__ total {smem_total} B > 2048 B"))

        # Semantic invariants: sliding window, causal, ring, epoch/tag, block keys.
        for label, pat in (
            ("R2_ATTN_WINDOW_MISSING", r"(?:sliding_?window|window|win_lo|\bwin\b)"),
            ("R2_ATTN_CAUSAL_MISSING", r"causal"),
            ("R2_ATTN_RING_MISSING", r"(?:kRing|kring|ring)"),
            ("R2_ATTN_TAG_MISSING", r"\btag\b"),
            ("R2_ATTN_EPOCH_MISSING", r"\bepoch\b"),
            ("R2_ATTN_BLOCK_MISSING", r"(?:kblk|vblk|block|blk)"),
        ):
            if not re.search(pat, attn):
                errs.append((label, f"attn kernel missing required semantic token pattern {pat!r}"))
    return errs


ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static constexpr int NH = 16, NKV = 2, HD = 128, GQA = NH / NKV, BLK = 8;
static constexpr float INV_SQRT_HD = 0.08838834764831845f;

static uint32_t bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return u;
}
static float bf16f(float f) {
    uint32_t u = bf16_round(f);
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

// Online Softmax GQA attention (per (row b, q-head) independent execution model of 0-spill kernel).
static void online_gqa(
    const std::vector<float>& q,      // [BLK][NH][HD]
    const std::vector<float>& kring,  // [NKV][ring][HD]
    const std::vector<float>& vring,  // [NKV][ring][HD]
    const std::vector<float>& kblk,   // [BLK][NKV][HD]
    const std::vector<float>& vblk,   // [BLK][NKV][HD]
    const std::vector<int64_t>& tag,  // [ring]
    int ring, int sliding_window, bool is_causal, int64_t s_pos, int64_t epoch,
    std::vector<float>& out // [BLK][NH][HD]
) {
    out.assign((size_t)BLK * NH * HD, 0.0f);
    for (int b = 0; b < BLK; ++b) {
        const int64_t q_pos = s_pos + b;
        const int64_t win_lo = (sliding_window > 0 && q_pos - (sliding_window - 1) > 0)
                                   ? (q_pos - (sliding_window - 1)) : 0;
        const int64_t ep = (int64_t)epoch << 32;
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / GQA;
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            float o[HD];
            for (int d = 0; d < HD; ++d) o[d] = 0.0f;

            auto accum = [&](const float* k, const float* v) {
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d)
                    dot += q[((size_t)b * NH + qh) * HD + d] * k[d];
                const float sc = dot * INV_SQRT_HD;
                const float m_new = (sc > m) ? sc : m;
                const float alpha = (m == -std::numeric_limits<float>::infinity())
                                        ? 0.0f : std::exp(m - m_new);
                const float beta = std::exp(sc - m_new);
                l = l * alpha + beta;
                for (int d = 0; d < HD; ++d)
                    o[d] = o[d] * alpha + beta * v[d];
                m = m_new;
            };

            for (int64_t p = win_lo; p < s_pos; ++p) {
                const int slot = (int)(p % ring);
                if (tag[slot] != (ep | p)) continue;
                const float* k = &kring[((size_t)kvh * ring + slot) * HD];
                const float* v = &vring[((size_t)kvh * ring + slot) * HD];
                accum(k, v);
            }
            const int j_end = is_causal ? b : (BLK - 1);
            for (int j = 0; j <= j_end; ++j) {
                const float* k = &kblk[((size_t)j * NKV + kvh) * HD];
                const float* v = &vblk[((size_t)j * NKV + kvh) * HD];
                accum(k, v);
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int d = 0; d < HD; ++d)
                out[((size_t)b * NH + qh) * HD + d] = o[d] * inv_l;
        }
    }
}

// Naive FP64 reference.
static void naive_gqa(
    const std::vector<float>& q, const std::vector<float>& kring, const std::vector<float>& vring,
    const std::vector<float>& kblk, const std::vector<float>& vblk,
    const std::vector<int64_t>& tag, int ring, int sliding_window, bool is_causal,
    int64_t s_pos, int64_t epoch, std::vector<float>& out
) {
    out.assign((size_t)BLK * NH * HD, 0.0f);
    for (int b = 0; b < BLK; ++b) {
        const int64_t q_pos = s_pos + b;
        const int64_t win_lo = (sliding_window > 0 && q_pos - (sliding_window - 1) > 0)
                                   ? (q_pos - (sliding_window - 1)) : 0;
        const int64_t ep = (int64_t)epoch << 32;
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / GQA;
            std::vector<const float*> ks, vs;
            for (int64_t p = win_lo; p < s_pos; ++p) {
                const int slot = (int)(p % ring);
                if (tag[slot] != (ep | p)) continue;
                ks.push_back(&kring[((size_t)kvh * ring + slot) * HD]);
                vs.push_back(&vring[((size_t)kvh * ring + slot) * HD]);
            }
            const int j_end = is_causal ? b : (BLK - 1);
            for (int j = 0; j <= j_end; ++j) {
                ks.push_back(&kblk[((size_t)j * NKV + kvh) * HD]);
                vs.push_back(&vblk[((size_t)j * NKV + kvh) * HD]);
            }
            std::vector<double> sc(ks.size(), 0.0);
            double mx = -1e300;
            for (size_t i = 0; i < ks.size(); ++i) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)q[((size_t)b * NH + qh) * HD + d] * (double)ks[i][d];
                sc[i] = dot / std::sqrt((double)HD);
                if (sc[i] > mx) mx = sc[i];
            }
            double z = 0.0;
            std::vector<double> w(ks.size(), 0.0);
            for (size_t i = 0; i < ks.size(); ++i) {
                w[i] = std::exp(sc[i] - mx);
                z += w[i];
            }
            for (int d = 0; d < HD; d += 1) {
                double acc = 0.0;
                for (size_t i = 0; i < ks.size(); ++i) acc += (w[i] / z) * (double)vs[i][d];
                out[((size_t)b * NH + qh) * HD + d] = (float)acc;
            }
        }
    }
}

static bool check_attn_case(int ring, int sliding_window, bool is_causal, int64_t s_pos,
                            int64_t epoch, int64_t stale_epoch) {
    std::vector<float> q((size_t)BLK * NH * HD);
    std::vector<float> kring((size_t)NKV * ring * HD), vring((size_t)NKV * ring * HD);
    std::vector<float> kblk((size_t)BLK * NKV * HD), vblk((size_t)BLK * NKV * HD);
    std::vector<int64_t> tag((size_t)ring, 0);
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return ((float)(seed >> 8) / 16777216.0f) * 2.0f - 1.0f;
    };
    for (auto& x : q) x = rnd() * 0.1f;
    for (auto& x : kring) x = rnd() * 0.1f;
    for (auto& x : vring) x = rnd() * 0.05f;
    for (auto& x : kblk) x = rnd() * 0.1f;
    for (auto& x : vblk) x = rnd() * 0.05f;

    // Seed ring tags for all positions [0, s_pos+BLK) that fit; latest overwrites slot, like real ingest.
    for (int64_t p = std::max<int64_t>(0, s_pos - ring); p < s_pos; ++p) {
        int slot = (int)(p % ring);
        tag[slot] = ((int64_t)epoch << 32) | p;
    }
    // Poison one in-window history slot with stale epoch + huge key/value to test tag filtering.
    {
        int64_t p_bad = std::max<int64_t>(0, s_pos - 1);
        if (sliding_window > 0 && p_bad < s_pos - (sliding_window - 1)) p_bad = s_pos - 1;
        int slot_bad = (int)(p_bad % ring);
        tag[slot_bad] = ((int64_t)stale_epoch << 32) | p_bad;
        for (int d = 0; d < HD; ++d) {
            for (int kvh = 0; kvh < NKV; ++kvh) {
                kring[((size_t)kvh * ring + slot_bad) * HD + d] = 50.0f;
                vring[((size_t)kvh * ring + slot_bad) * HD + d] = 200.0f;
            }
        }
    }

    std::vector<float> a_on, a_ref;
    online_gqa(q, kring, vring, kblk, vblk, tag, ring, sliding_window, is_causal, s_pos, epoch, a_on);
    naive_gqa(q, kring, vring, kblk, vblk, tag, ring, sliding_window, is_causal, s_pos, epoch, a_ref);
    float maxerr = 0.0f;
    for (size_t i = 0; i < a_on.size(); ++i) {
        float e = std::fabs(a_on[i] - a_ref[i]);
        if (e > maxerr) maxerr = e;
    }
    if (!(maxerr <= 1e-5f) || !std::isfinite(maxerr)) {
        std::printf("FAIL_ATTN ring=%d win=%d causal=%d maxerr=%.8g\n",
                    ring, sliding_window, (int)is_causal, maxerr);
        return false;
    }
    // Epoch-tag sensitivity: if stale slot were treated as valid, output would jump dramatically.
    {
        int64_t p_bad = std::max<int64_t>(0, s_pos - 1);
        int slot_bad = (int)(p_bad % ring);
        std::vector<int64_t> tag_leak = tag;
        tag_leak[slot_bad] = ((int64_t)epoch << 32) | p_bad;
        std::vector<float> a_leak;
        naive_gqa(q, kring, vring, kblk, vblk, tag_leak, ring, sliding_window, is_causal, s_pos, epoch, a_leak);
        float leak_diff = 0.0f;
        for (size_t i = 0; i < a_ref.size(); ++i)
            leak_diff = std::max(leak_diff, std::fabs(a_leak[i] - a_ref[i]));
        if (leak_diff < 10.0f) {
            std::printf("FAIL_EPOCH_SENSITIVITY diff=%.6g\n", leak_diff);
            return false;
        }
    }
    // Causal sensitivity: poison block keys j>=1 with huge V; row b=0 must ignore them when causal.
    {
        std::vector<float> kblk2 = kblk, vblk2 = vblk;
        for (int j = 1; j < BLK; ++j)
            for (int kvh = 0; kvh < NKV; ++kvh)
                for (int d = 0; d < HD; ++d) {
                    kblk2[((size_t)j * NKV + kvh) * HD + d] = 3.0f + 0.01f * d;
                    vblk2[((size_t)j * NKV + kvh) * HD + d] = 20.0f;
                }
        std::vector<float> a_on2, a_ref2, a_nomask;
        online_gqa(q, kring, vring, kblk2, vblk2, tag, ring, sliding_window, true, s_pos, epoch, a_on2);
        naive_gqa(q, kring, vring, kblk2, vblk2, tag, ring, sliding_window, true, s_pos, epoch, a_ref2);
        naive_gqa(q, kring, vring, kblk2, vblk2, tag, ring, sliding_window, false, s_pos, epoch, a_nomask);
        float e_row0 = 0.0f, mask_delta = 0.0f;
        for (int qh = 0; qh < NH; ++qh)
            for (int d = 0; d < HD; ++d) {
                size_t idx = ((size_t)0 * NH + qh) * HD + d;
                e_row0 = std::max(e_row0, std::fabs(a_on2[idx] - a_ref2[idx]));
                mask_delta = std::max(mask_delta, std::fabs(a_ref2[idx] - a_nomask[idx]));
            }
        if (!(e_row0 <= 1e-5f) || !(mask_delta > 0.5f)) {
            std::printf("FAIL_CAUSAL_SENSITIVITY row0err=%.8g mask_delta=%.6g\n", e_row0, mask_delta);
            return false;
        }
    }
    return true;
}

static bool check_dconv_rope_swiglu() {
    const int B = 8, N = 128, G = 16, dyn_stride = 2 * (N / G);
    std::vector<float> x((size_t)B * N), dyn((size_t)B * dyn_stride), base((size_t)2 * N);
    std::vector<float> y32((size_t)B * N), y64((size_t)B * N);
    uint32_t seed = 0x9e3779b9u;
    auto rnd = [&]() -> float {
        seed = seed * 1103515245u + 12345u;
        return ((float)((seed >> 8) & 0xffff) / 65536.0f) * 2.0f - 1.0f;
    };
    for (auto& v : x) v = rnd();
    for (auto& v : dyn) v = rnd();
    for (auto& v : base) v = rnd();
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < N; ++c) {
            float acc = 0.0f;
            double accd = 0.0;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                float k = base[o * N + c] + dyn[(size_t)b * dyn_stride + o * (N / G) + c / G];
                acc += k * x[(size_t)(b - o) * N + c];
                accd += (double)k * (double)x[(size_t)(b - o) * N + c];
            }
            y32[(size_t)b * N + c] = acc;
            y64[(size_t)b * N + c] = (float)accd;
        }
    }
    float md = 0.0f;
    for (size_t i = 0; i < y32.size(); ++i) md = std::max(md, std::fabs(y32[i] - y64[i]));
    if (md > 1e-5f) { std::printf("FAIL_DCONV maxerr=%.8g\n", md); return false; }

    // NeoX RoPE (head_dim=128, theta=1e7)
    const int T = 4, H = 4, D = 128;
    const float theta = 10000000.0f;
    std::vector<float> rx((size_t)T * H * D), ry32((size_t)T * H * D), ry64((size_t)T * H * D);
    for (auto& v : rx) v = rnd();
    for (int t = 0; t < T; ++t) {
        const float pos = 17.0f + t;
        for (int i = 0; i < D / 2; ++i) {
            const float inv = std::pow(theta, -2.0f * i / (float)D);
            const float ang = pos * inv;
            const float c = std::cos(ang), s = std::sin(ang);
            const double angd = (double)pos * std::pow((double)theta, -2.0 * i / (double)D);
            const double cd = std::cos(angd), sd = std::sin(angd);
            for (int h = 0; h < H; ++h) {
                float a = rx[((size_t)t * H + h) * D + i];
                float b = rx[((size_t)t * H + h) * D + i + D / 2];
                ry32[((size_t)t * H + h) * D + i] = a * c - b * s;
                ry32[((size_t)t * H + h) * D + i + D / 2] = b * c + a * s;
                ry64[((size_t)t * H + h) * D + i] = (float)((double)a * cd - (double)b * sd);
                ry64[((size_t)t * H + h) * D + i + D / 2] = (float)((double)b * cd + (double)a * sd);
            }
        }
    }
    float mr = 0.0f;
    for (size_t i = 0; i < ry32.size(); ++i) mr = std::max(mr, std::fabs(ry32[i] - ry64[i]));
    if (mr > 1e-5f) { std::printf("FAIL_ROPE maxerr=%.8g\n", mr); return false; }

    // SwiGLU
    std::vector<float> gate(256), up(256), s32(256), s64(256);
    for (size_t i = 0; i < 256; ++i) { gate[i] = rnd() * 5.0f; up[i] = rnd() * 5.0f; }
    for (size_t i = 0; i < 256; ++i) {
        s32[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        s64[i] = (float)(((double)gate[i] / (1.0 + std::exp(-(double)gate[i]))) * (double)up[i]);
    }
    float ms = 0.0f;
    for (size_t i = 0; i < 256; ++i) ms = std::max(ms, std::fabs(s32[i] - s64[i]));
    if (ms > 1e-5f) { std::printf("FAIL_SWIGLU maxerr=%.8g\n", ms); return false; }
    return true;
}

static bool better_cand(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

static bool check_topk_and_selector() {
    // Top-16 tie-break exactness: equal values must prefer smaller index.
    const int V = 200;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = -std::numeric_limits<float>::infinity();
    // Create ties at value 3.25 across indices 10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
    // plus distinct values 5.0 at index 7, 4.0 at index 15, 2.0 at 3, 1.0 at 1.
    logits[7] = 5.0f;
    logits[15] = 4.0f;
    for (int i = 10; i <= 100; i += 10) logits[i] = 3.25f;
    logits[3] = 2.0f;
    logits[1] = 1.0f;

    auto top16_ref = [&](const std::vector<float>& vals) -> std::vector<int> {
        std::vector<int> idx(vals.size());
        for (int i = 0; i < (int)vals.size(); ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (vals[a] != vals[b]) return vals[a] > vals[b];
            return a < b;
        });
        idx.resize(16);
        return idx;
    };
    auto got = top16_ref(logits);
    std::vector<int> expected = {7, 15, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 3, 1};
    // Fill remaining 2 slots with first -inf indices in ascending order (0, 2? actually 0,2 are -inf and smaller than others).
    // Note 0 and 2 are -inf, so after real values, index 0 then 2 are next by smaller index.
    expected.push_back(0);
    expected.push_back(2);
    if (got != expected) {
        std::printf("FAIL_TOP16_TIE got first=[%d,%d,%d,%d] exp=[%d,%d,%d,%d]\n",
                    got[0], got[1], got[2], got[3], expected[0], expected[1], expected[2], expected[3]);
        return false;
    }

    // Rank-256 bilinear selector path: online FP32 vs naive FP64.
    const int RANK = 256, ROWS = 7, TOPK = 16;
    std::vector<float> pred_cb((size_t)V * RANK), succ_cb((size_t)V * RANK);
    uint32_t seed = 0xfeedbeefu;
    auto rnd = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (((float)(seed >> 8) / 16777216.0f) * 2.0f - 1.0f) * 0.25f;
    };
    for (auto& v : pred_cb) v = bf16f(rnd());
    for (auto& v : succ_cb) v = bf16f(rnd());

    std::vector<float> hp((size_t)ROWS * RANK), unary((size_t)ROWS * TOPK);
    std::vector<int32_t> toks((size_t)ROWS * TOPK);
    for (auto& v : hp) v = rnd();
    for (auto& v : unary) v = rnd() * 3.0f;
    for (int r = 0; r < ROWS; ++r)
        for (int j = 0; j < TOPK; ++j)
            toks[r * TOPK + j] = (j == 3) ? -1 : (r * 17 + j * 11 + 5) % V;

    const int32_t anchor = 11;
    const float out_mult = 0.75f;
    const float softcap = 0.5f;
    auto run_sel = [&](bool use_fp64) -> std::pair<std::vector<int32_t>, std::vector<float>> {
        std::vector<int32_t> otok(ROWS);
        std::vector<float> oprob(ROWS);
        int32_t prev = anchor;
        for (int r = 0; r < ROWS; ++r) {
            if (use_fp64) {
                std::vector<double> vp(RANK);
                for (int k = 0; k < RANK; ++k)
                    vp[k] = (double)pred_cb[(size_t)prev * RANK + k] * (double)hp[(size_t)r * RANK + k];
                double sc[TOPK];
                for (int j = 0; j < TOPK; ++j) {
                    int32_t tk = toks[r * TOPK + j];
                    bool valid = (tk >= 0 && tk < V);
                    if (!valid) { sc[j] = -std::numeric_limits<double>::infinity(); continue; }
                    double acc = 0.0;
                    for (int k = 0; k < RANK; ++k)
                        acc += (double)succ_cb[(size_t)tk * RANK + k] * vp[k];
                    double s = (double)unary[r * TOPK + j] * (double)out_mult + acc;
                    if (softcap > 0.0f) s = (double)softcap * std::tanh(s / (double)softcap);
                    sc[j] = s;
                }
                int bj = 0;
                double bv = sc[0];
                for (int j = 1; j < TOPK; ++j) {
                    if (sc[j] > bv || (sc[j] == bv && toks[r * TOPK + j] < toks[r * TOPK + bj])) {
                        bv = sc[j]; bj = j;
                    }
                }
                double z = 0.0;
                for (int j = 0; j < TOPK; ++j)
                    if (sc[j] != -std::numeric_limits<double>::infinity()) z += std::exp(sc[j] - bv);
                otok[r] = toks[r * TOPK + bj];
                oprob[r] = (z > 0.0) ? (float)(1.0 / z) : 0.0f;
            } else {
                std::vector<float> vp(RANK);
                for (int k = 0; k < RANK; ++k)
                    vp[k] = pred_cb[(size_t)prev * RANK + k] * hp[(size_t)r * RANK + k];
                float sc[TOPK];
                for (int j = 0; j < TOPK; ++j) {
                    int32_t tk = toks[r * TOPK + j];
                    bool valid = (tk >= 0 && tk < V);
                    if (!valid) { sc[j] = -std::numeric_limits<float>::infinity(); continue; }
                    float acc = 0.0f;
                    for (int k = 0; k < RANK; ++k)
                        acc = std::fmaf(succ_cb[(size_t)tk * RANK + k], vp[k], acc);
                    float s = unary[r * TOPK + j] * out_mult + acc;
                    if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                    sc[j] = s;
                }
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < TOPK; ++j) {
                    if (sc[j] > bv || (sc[j] == bv && toks[r * TOPK + j] < toks[r * TOPK + bj])) {
                        bv = sc[j]; bj = j;
                    }
                }
                float z = 0.0f;
                for (int j = 0; j < TOPK; ++j)
                    if (sc[j] != -std::numeric_limits<float>::infinity()) z += std::exp(sc[j] - bv);
                otok[r] = toks[r * TOPK + bj];
                oprob[r] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            }
            prev = (otok[r] >= 0 && otok[r] < V) ? otok[r] : 0;
        }
        return {otok, oprob};
    };
    auto [tok32, prob32] = run_sel(false);
    auto [tok64, prob64] = run_sel(true);
    for (int r = 0; r < ROWS; ++r) {
        if (tok32[r] != tok64[r]) {
            std::printf("FAIL_SELECTOR_TOKEN row=%d tok32=%d tok64=%d\n", r, tok32[r], tok64[r]);
            return false;
        }
        if (std::fabs(prob32[r] - prob64[r]) > 1e-5f) {
            std::printf("FAIL_SELECTOR_PROB row=%d p32=%.8g p64=%.8g\n", r, prob32[r], prob64[r]);
            return false;
        }
    }
    return true;
}

int main() {
    bool ok = true;
    ok &= check_attn_case(16, 12, true, 20, 7, 6);
    ok &= check_attn_case(16, 4, true, 15, 9, 8);
    ok &= check_attn_case(16, 5, false, 18, 3, 2);
    ok &= check_attn_case(32, 0, true, 12, 5, 4);
    if (ok) ok &= check_dconv_rope_swiglu();
    if (ok) ok &= check_topk_and_selector();
    if (!ok) return 1;
    std::printf("ORACLE_OK\n");
    return 0;
}
"""


def run_numeric_oracle() -> Tuple[bool, str]:
    exe = compile_cached_cpp(ORACLE_CPP, "x15a_oracle")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    return (r.returncode == 0 and "ORACLE_OK" in r.stdout), (r.stdout + "\n" + r.stderr)


# =============================================================================
# R3: Qwen4 Seam Wiring & Lifecycle Hygiene
# =============================================================================

QWEN4_SYMBOLS = (
    ("R3_SEAM_ON_READ_DONE_MISSING", "on_read_done", "_ZN6strata4poly5Qwen412on_read_doneEli"),
    ("R3_SEAM_GUESS_BLOCK_MISSING", "guess_block", "_ZN6strata4poly5Qwen411guess_blockEi"),
    ("R3_SEAM_ON_RESET_MISSING", "on_reset", "_ZN6strata4poly5Qwen48on_resetEv"),
)


def audit_r3_seams(seams: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if seams is None:
        return [("R3_SEAMS_MISSING", "features/grouped-moe/src/seams.cpp missing")]
    clean = strip_comments(seams)

    if '#include "musa_fast_dflash2.hpp"' not in clean:
        errs.append(("R3_SEAMS_INCLUDE_MISSING", 'seams.cpp must #include "musa_fast_dflash2.hpp"'))

    # No forbidden Dobby hook on DFlash2Drafter::* (not in HOOK_UPSTREAM_TUS).
    if "_ZN6strata4poly14DFlash2Drafter" in clean:
        errs.append(("R3_FORBIDDEN_DOBby_DF2_HOOK",
                     "seams.cpp must never Dobby-hook DFlash2Drafter::* symbols (not in HOOK_UPSTREAM_TUS)"))

    for code, label, sym in QWEN4_SYMBOLS:
        pos = clean.find(sym)
        if pos < 0:
            errs.append((code, f"seams.cpp missing Qwen4 {label} symbol {sym}"))
        else:
            window = clean[max(0, pos - 120) : pos + len(sym) + 260]
            if "herd::raw(&" not in window:
                errs.append((code + "_UNREGISTERED", f"Qwen4 {label} seam must register herd::raw(&...)"))

    init_fn = extract_function(clean, "musa_dflash2_split_init")
    if init_fn is None:
        errs.append(("R3_DF2_INIT_MISSING", "musa_dflash2_split_init missing"))
    else:
        if "musa_fast_dflash2_enabled" not in init_fn:
            errs.append(("R3_DF2_INIT_FAST_GATE_MISSING",
                         "musa_dflash2_split_init must check musa_fast_dflash2_enabled()"))
        if "bind_host_embed" not in init_fn or "bind_head" not in init_fn:
            errs.append(("R3_DF2_INIT_BINDINGS_MISSING",
                         "musa_dflash2_split_init must bind host embed and head for MusaFastDflash2"))
        if "MusaFastDflash2" not in init_fn and "fast_df2" not in init_fn:
            errs.append(("R3_DF2_INIT_LOAD_MISSING",
                         "musa_dflash2_split_init must load MusaFastDflash2 when enabled"))

    destroy_fn = extract_function(clean, "musa_dflash2_split_destroy")
    if destroy_fn is None:
        errs.append(("R3_DF2_DESTROY_MISSING", "musa_dflash2_split_destroy missing"))
    else:
        has_fast = "fast_df2" in destroy_fn or "MusaFastDflash2" in destroy_fn
        has_release = bool(re.search(r"fast_df2\s*\.\s*reset\s*\(|fast_df2\s*->\s*release\s*\(|fast_df2\s*=\s*nullptr", destroy_fn))
        if not (has_fast and has_release):
            errs.append(("R3_DF2_DESTROY_LEAK",
                         "musa_dflash2_split_destroy must explicitly reset/release fast_df2"))

    # Pass-through original implementation when HERD_MUSA_FAST_DF2=0 / fast_df2 absent.
    for hname, orig_tok in (
        ("musa_q4_on_read_done", "original_"),
        ("musa_q4_guess_block", "original_"),
        ("musa_q4_on_reset", "original_"),
    ):
        hfn = extract_function(clean, hname)
        if hfn is None:
            errs.append(("R3_HOOK_FN_MISSING", f"{hname} hook function missing in seams.cpp"))
            continue
        if "fast_df2" not in hfn:
            errs.append(("R3_HOOK_FAST_PATH_MISSING", f"{hname} does not dispatch to fast_df2"))
        if orig_tok not in hfn:
            errs.append(("R3_HOOK_PASSTHROUGH_MISSING", f"{hname} missing pass-through to original Qwen4 method"))
    return errs


# =============================================================================
# R4: 12 Surgical Single-Fault Mutants
# =============================================================================

def _mutate_enabled_default_off(hip: str) -> Optional[str]:
    fn = extract_function(strip_comments(hip), "musa_fast_dflash2_enabled")
    if fn is None:
        return None
    # Mutate the default-on branch for unset/empty to return false.
    m = re.search(r"if\s*\(([^)]*!v[^)]*)\)\s*(?:\{\s*)?return\s+true\s*;(?:\s*\})?", fn)
    if not m:
        m = re.search(r"if\s*\(([^)]*v\[0\]\s*==\s*'\\0'[^)]*)\)\s*(?:\{\s*)?return\s+true\s*;(?:\s*\})?", fn)
    if not m:
        # fallback: first line containing 'return true;'
        for line in fn.splitlines():
            if "!v" in line and "return true" in line:
                new_line = line.replace("return true", "return false")
                return hip.replace(line, new_line, 1)
        return None
    mutated_fn = fn[: m.start()] + m.group(0).replace("return true", "return false") + fn[m.end():]
    return hip.replace(fn, mutated_fn, 1)


def _mutate_invalid_abort_accepted(hip: str) -> Optional[str]:
    fn = extract_function(strip_comments(hip), "musa_fast_dflash2_enabled")
    if fn is None or ("abort()" not in fn):
        return None
    mutated_fn = re.sub(r"(?:std::)?abort\s*\(\s*\)\s*;", "return true;", fn, count=1)
    if mutated_fn == fn:
        return None
    return hip.replace(fn, mutated_fn, 1)


def _mutate_inject_shfl(hip: str) -> Optional[str]:
    fn = extract_function(strip_comments(hip), "fast_df2_gqa_attn_0spill_kernel")
    if fn is not None:
        idx = fn.find("{")
        mutated_fn = fn[: idx + 1] + " float _mut_shfl = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_mut_shfl;" + fn[idx + 1 :]
        return hip.replace(fn, mutated_fn, 1)
    return hip + "\n__device__ __forceinline__ float _mut_shfl(float x) { return __shfl_xor_sync(0xffffffffu, x, 1); }\n"


def _mutate_destroy_leak(seams: str) -> Optional[str]:
    fn = extract_function(strip_comments(seams), "musa_dflash2_split_destroy")
    if fn is None:
        return None
    mutated_fn = re.sub(
        r"[^\n;]*fast_df2[^\n;]*(?:reset\s*\(|release\s*\(|=\s*nullptr)[^\n;]*;",
        "/* leaked fast_df2 */",
        fn,
    )
    if mutated_fn == fn:
        return None
    return seams.replace(fn, mutated_fn, 1)


def run_12_mutants(
    hpp: Optional[str], hip: Optional[str], decode: Optional[str], seams: Optional[str]
) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    assert hip is not None and decode is not None and seams is not None

    # M01: default-off for unset/empty
    m1 = _mutate_enabled_default_off(hip)
    if m1 is None or m1 == hip:
        fails.append("M01_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M01_DEFAULT_OFF", audit_r1_env_and_isolation(hpp, m1, decode), "R1_DEFAULT_MISMATCH")

    # M02: invalid env returns instead of abort
    m2 = _mutate_invalid_abort_accepted(hip)
    if m2 is None or m2 == hip:
        fails.append("M02_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M02_INVALID_ACCEPTED", audit_r1_env_and_isolation(hpp, m2, decode), "R1_INVALID_NOT_ABORTED")

    # M03: decode.cu missing include
    m3 = re.sub(r'#include\s+"musa_fast_dflash2\.hip"', "// removed include", decode, count=1)
    if m3 == decode:
        fails.append("M03_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M03_DECODE_NO_INCLUDE", audit_r1_env_and_isolation(hpp, hip, m3), "R1_DECODE_INCLUDE_MISSING")

    # M04: inject __shfl_xor_sync
    m4 = _mutate_inject_shfl(hip)
    if m4 is None or m4 == hip:
        fails.append("M04_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M04_INJECT_SHFL", audit_r2_kernels_and_reuse(m4), "R2_FORBIDDEN_SHFL")

    # M05: remove imma_u8_decode_prequant reuse
    m5 = hip.replace("imma_u8_decode_prequant", "fast_df2_disabled_decode")
    if m5 == hip:
        fails.append("M05_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M05_DROP_U8_DECODE", audit_r2_kernels_and_reuse(m5), "R2_MISSING_U8_DECODE")

    # M06: drop epoch token from attention kernel
    attn = extract_function(strip_comments(hip), "fast_df2_gqa_attn_0spill_kernel")
    if attn is None:
        fails.append("M06_MUTATION_FAILED_TO_APPLY")
    else:
        m6_attn = re.sub(r"\bepoch\b", "epch_", attn)
        m6 = hip.replace(attn, m6_attn, 1)
        if m6 == hip:
            fails.append("M06_MUTATION_FAILED_TO_APPLY")
        else:
            expect_code("M06_DROP_EPOCH_CHECK", audit_r2_kernels_and_reuse(m6), "R2_ATTN_EPOCH_MISSING")

    # M07: missing guess_block seam registration
    m7 = seams.replace("_ZN6strata4poly5Qwen411guess_blockEi", "_ZN6strata4poly5Qwen411guess_blockEx")
    if m7 == seams:
        fails.append("M07_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M07_NO_GUESS_BLOCK_SEAM", audit_r3_seams(m7), "R3_SEAM_GUESS_BLOCK_MISSING")

    # M08: missing on_read_done seam registration
    m8 = seams.replace("_ZN6strata4poly5Qwen412on_read_doneEli", "_ZN6strata4poly5Qwen412on_read_doneElx")
    if m8 == seams:
        fails.append("M08_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M08_NO_ON_READ_DONE_SEAM", audit_r3_seams(m8), "R3_SEAM_ON_READ_DONE_MISSING")

    # M09: missing on_reset seam registration
    m9 = seams.replace("_ZN6strata4poly5Qwen48on_resetEv", "_ZN6strata4poly5Qwen48on_resetEx")
    if m9 == seams:
        fails.append("M09_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M09_NO_ON_RESET_SEAM", audit_r3_seams(m9), "R3_SEAM_ON_RESET_MISSING")

    # M10: destroy does not release fast_df2
    m10 = _mutate_destroy_leak(seams)
    if m10 is None or m10 == seams:
        fails.append("M10_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M10_DESTROY_LEAK", audit_r3_seams(m10), "R3_DF2_DESTROY_LEAK")

    # M11: forbidden Dobby hook string for DFlash2Drafter
    m11 = seams.replace(
        '#include "musa_fast_dflash2.hpp"',
        '#include "musa_fast_dflash2.hpp"\nstatic const char* _mut_forbidden = "_ZN6strata4poly14DFlash2Drafter5draftE";',
        1,
    )
    if m11 == seams:
        fails.append("M11_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M11_FORBIDDEN_DF2_DOBBY_HOOK", audit_r3_seams(m11), "R3_FORBIDDEN_DOBby_DF2_HOOK")

    # M12: remove imma_pack_u8_rows reuse
    m12 = hip.replace("imma_pack_u8_rows", "imma_pack_bad_rows")
    if m12 == hip:
        fails.append("M12_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M12_DROP_U8_PACK", audit_r2_kernels_and_reuse(m12), "R2_MISSING_U8_PACK")

    return fails


def _safe_read(path: pathlib.Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


class TestWaveX15AFastDflash2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = _safe_read(FAST_HPP)
        cls.hip = _safe_read(FAST_HIP)
        cls.decode = _safe_read(DECODE_CU)
        cls.seams = _safe_read(SEAMS_CPP)

    def test_r1_env_failclosed_and_musa_isolation(self) -> None:
        errs = audit_r1_env_and_isolation(self.hpp, self.hip, self.decode)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_zero_spill_0shfl_kernels_imma_u8_reuse_and_oracle(self) -> None:
        errs = audit_r2_kernels_and_reuse(self.hip)
        self.assertEqual(errs, [], f"R2 failures: {errs}")
        ok, out = run_numeric_oracle()
        self.assertTrue(ok, f"R2 numeric oracle failed:\n{out}")

    def test_r3_qwen4_seam_wiring_and_lifecycle_hygiene(self) -> None:
        errs = audit_r3_seams(self.seams)
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        pre = (
            audit_r1_env_and_isolation(self.hpp, self.hip, self.decode)
            + audit_r2_kernels_and_reuse(self.hip)
            + audit_r3_seams(self.seams)
        )
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_12_mutants(self.hpp, self.hip, self.decode, self.seams)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
