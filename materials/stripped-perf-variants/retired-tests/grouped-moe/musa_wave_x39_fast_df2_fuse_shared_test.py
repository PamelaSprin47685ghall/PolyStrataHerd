#!/usr/bin/env python3
"""Wave X39-2 Independent Adversarial QA Suite:
FastDF2 4 Fused Elementwise+Quant Kernels + SFU + SharedWeights Zero-Copy Dual-Slot Async API.

Constrained Combinatorial Testing (CCT) & Algorithm G Coordinate Design
Ordered Requirement List (N = 5, preserving dependency & precedence):
  R1_STATIC_SFU_AND_ISOLATION           : Full-file __MUSA_BUILD__ guard; dual-branch header
                                          (MUSA + non-MUSA compile-verified stub); 0 __shfl*,
                                          0 atomic*, 0 inttoptr; strict 0 local arrays in fused
                                          kernels; SMEM <= 1280 B; herd_musa_fast_math.cuh SFU
                                          adoption on fused + hot attn/norm kernels; preserved
                                          original 4 fallback kernels + sync draft();
                                          SharedWeights via std::shared_ptr<SharedWeights>;
                                          no cudaStreamSynchronize/cudaEventSynchronize in
                                          draft_launch.
  R2_ENV_FAILCLOSED_CCT                 : 10-point subprocess CCT on real extracted
                                          musa_fast_df2_fuse_quant_enabled() for
                                          HERD_MUSA_FAST_DF2_FUSE_QUANT.
  R3_FUSED_KERNELS_256FIBER_0ULP_ORACLE : Real-extracted 4 fused kernels (signature-adapted)
                                          under 256-fiber ucontext CTA simulator with 4 thread
                                          schedules + 0xA5 SMEM poisoning + leading/trailing
                                          mprotect OOB guard pages, covering b={0,1,2,5,7,B},
                                          ZeroRow, AllNeg, Extreme, Impulse, SwigluSat(+-100),
                                          dyn_half corruption trap, N=2048/I=6144.
  R4_SHARED_WEIGHTS_AND_ASYNC_RUNTIME   : Real musa_fast_dflash2.{hpp,hip} compiled against an
                                          instrumented Mock CUDA Runtime driving a table of
                                          feasible Algorithm G intersections across:
                                            {Ownership/Lifecycle} x {Env x Geom x U4/U8} x
                                            {StreamWait x Reentrancy x ErrorRollback x InflightReset}.
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS   : 17 single-fault mutants across R1/R2/R3/R4 proving
                                          100% mutant kill rate (incl. pointer-level slot aliasing,
                                          gamma==0 RMS/quant zero-div, missing barrier, inflight flag).

Pure CPU (c++ -std=c++20). Never touches remote GPU or modifies implementation files.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import signal
import struct
import subprocess
import tempfile
import unittest
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"
FAST_HPP = GM_SRC / "musa_fast_dflash2.hpp"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x39_df2_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

ENV_NAME = "HERD_MUSA_FAST_DF2_FUSE_QUANT"
ENV_FN = "musa_fast_df2_fuse_quant_enabled"

FUSED_KERNELS: Tuple[str, ...] = (
    "fast_df2_rms_norm_quant_u8_kernel",
    "fast_df2_conv_prepare_quant_u8_kernel",
    "fast_df2_conv_res_rms_quant_u8_kernel",
    "fast_df2_swiglu_quant_u8_kernel",
)

ORIGINAL_KERNELS: Tuple[str, ...] = (
    "fast_df2_rms_norm_kernel",
    "fast_df2_conv_prepare_kernel",
    "fast_df2_conv_res_rms_kernel",
    "fast_df2_swiglu_fused_kernel",
)

SFU_HOT_KERNELS: Tuple[str, ...] = (
    "fast_df2_rms_norm_quant_u8_kernel",
    "fast_df2_conv_res_rms_quant_u8_kernel",
    "fast_df2_swiglu_quant_u8_kernel",
    "fast_df2_norm_rope_qkv_split_kernel",
    "fast_df2_gqa_attn_0spill_kernel",
    "fast_df2_gqa_attn_splitk_part_kernel",
    "fast_df2_gqa_attn_splitk_merge_kernel",
)

REQUIRED_NEW_METHODS: Tuple[Tuple[str, str], ...] = (
    (
        "clone_shared_weights_from",
        r"\bbool\s+clone_shared_weights_from\s*\(\s*const\s+MusaFastDflash2\s*&\s*\w*\s*,\s*std::string\s*&\s*\w*\s*\)",
    ),
    (
        "draft_launch",
        r"\bbool\s+draft_launch\s*\(\s*const\s+float\s*\*\s*\w*\s*,\s*int\s+\w*\s*,\s*int64_t\s+\w*\s*,"
        r"\s*int32_t\s+\w*\s*,\s*int\s+\w*\s*,\s*void\s*\*\s*\w*\s*,\s*std::string\s*&\s*\w*\s*\)",
    ),
    (
        "draft_finish",
        r"\bbool\s+draft_finish\s*\(\s*int\s+\w*\s*,\s*int32_t\s*\*\s*\w*\s*,\s*float\s*\*\s*\w*\s*,"
        r"\s*std::string\s*&\s*\w*\s*\)",
    ),
)

# 10-point Constrained Combinatorial Testing table for R2 fail-closed env switch.
ENV_CCT_ROWS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset_default_on", None, 1),
    ("empty_default_on", "", 1),
    ("explicit_on", "1", 1),
    ("explicit_off", "0", 0),
    ("bad_2", "2", None),
    ("bad_neg", "-1", None),
    ("bad_true", "true", None),
    ("bad_01", "01", None),
    ("bad_trailing_space", "1 ", None),
    ("bad_alpha", "abc", None),
)

ISOLATED_DF2_ENV_KEYS: Tuple[str, ...] = (
    "HERD_MUSA_FAST_DF2",
    "HERD_MUSA_FAST_DF2_U4",
    "HERD_MUSA_FAST_DF2_G32",
    "HERD_MUSA_FAST_DF2_PROF",
    "HERD_MUSA_FAST_DF2_PART256",
    "HERD_MUSA_FAST_DF2_TOPK_B16",
    ENV_NAME,
)


# =============================================================================
# Section 1: C++/CUDA Lexical, Extraction & SMEM/Local-Array Audit Helpers
# =============================================================================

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
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?(?:[A-Za-z_]\w*::)*\b{re.escape(name)}\s*\("
    )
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
            if any(
                k in prev_ln
                for k in ("__global__", "__device__", "__host__", "__launch_bounds__", "template", "__forceinline__")
            ):
                start = prev_nl + 1
                continue
            break
        return src[start : rb + 1]
    return None


def extract_all_device_helpers(clean: str) -> List[str]:
    helpers: List[str] = []
    pos = 0
    pat = re.compile(r"(?:^|\n)[ \t]*(?:template\s*<[^>]*>\s*)?(?:static\s+)?(?:__device__|__forceinline__\s+__device__)\b")
    while True:
        m = pat.search(clean, pos)
        if not m:
            break
        ls = clean.rfind("\n", 0, m.start() + 1) + 1
        lb = clean.find("{", m.end())
        if lb < 0:
            break
        hdr = clean[ls:lb]
        if "__global__" in hdr or ";" in hdr:
            pos = m.end()
            continue
        rb = find_matching(clean, lb, "{", "}")
        if rb < 0:
            break
        helpers.append(clean[ls : rb + 1])
        pos = rb + 1
    return helpers


def _musa_guard_violations(src: str) -> List[int]:
    viol: List[int] = []
    stack: List[Tuple[bool, bool]] = []
    in_block = False
    for idx, raw in enumerate(src.splitlines(), start=1):
        line = raw
        if in_block:
            end_i = line.find("*/")
            if end_i < 0:
                continue
            line = line[end_i + 2 :]
            in_block = False
        while "/*" in line:
            s_i = line.find("/*")
            e_i = line.find("*/", s_i + 2)
            if e_i < 0:
                line = line[:s_i]
                in_block = True
                break
            line = line[:s_i] + line[e_i + 2 :]
        sl = line.find("//")
        if sl >= 0:
            line = line[:sl]
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            d = s[1:].strip()
            if d.startswith(("ifndef", "define", "include")) and "HERD_MUSA_FAST_DFLASH2_HIP" in d:
                continue
            if d.startswith("include") and "musa_fast_dflash2.hpp" in d:
                continue
            if d.startswith("if"):
                parent_m = stack[-1][0] if stack else False
                is_m = bool(re.search(r"__MUSA_BUILD__", d))
                stack.append((is_m or parent_m, parent_m))
            elif d.startswith("elif"):
                if stack:
                    _, parent_m = stack.pop()
                    is_m = bool(re.search(r"__MUSA_BUILD__", d))
                    stack.append((is_m or parent_m, parent_m))
            elif d.startswith("else"):
                if stack:
                    _, parent_m = stack.pop()
                    stack.append((parent_m, parent_m))
            elif d.startswith("endif"):
                if stack:
                    stack.pop()
            continue
        active_musa = stack[-1][0] if stack else False
        if not active_musa:
            viol.append(idx)
    return viol


_TYPE_BYTES: Dict[str, int] = {
    "float": 4, "int": 4, "unsigned": 4, "unsigned int": 4, "uint32_t": 4, "int32_t": 4,
    "uint8_t": 1, "int8_t": 1, "char": 1, "uint16_t": 2, "int16_t": 2, "short": 2,
    "double": 8, "int64_t": 8, "uint64_t": 8,
    "float2": 8, "uint2": 8, "int2": 8, "float4": 16, "uint4": 16, "int4": 16,
    "__half": 2, "__half2": 4, "half": 2, "half2": 4,
}


def _field_bytes(decl_stmt: str) -> int:
    s = re.sub(r"\b(?:alignas\s*\([^)]*\)|__align__\s*\([^)]*\)|volatile|const)\b", "", decl_stmt).strip()
    if not s:
        return 0
    m = re.match(r"^(unsigned\s+int|[A-Za-z_]\w*)\s+(.+)$", s)
    if not m:
        return 0
    eb = _TYPE_BYTES.get(re.sub(r"\s+", " ", m.group(1)), 4)
    total = 0
    for item in m.group(2).split(","):
        item = item.strip()
        if not item:
            continue
        dims = [int(x) for x in re.findall(r"\[\s*(\d+)\s*\]", item)]
        prod = 1
        for d in dims:
            prod *= d
        total += prod * eb
    return total


def parse_shared_decls(kernel_src: str) -> Tuple[int, List[str]]:
    total = 0
    var_names: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", kernel_src[pos:])
        if not m:
            break
        start = pos + m.end()
        tail = kernel_src[start:]
        skip = re.match(r"\s*(?:(?:alignas|__align__)\s*\([^)]*\)\s*|volatile\s*)*", tail)
        cur = start + (skip.end() if skip else 0)
        m_agg = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", kernel_src[cur:])
        if m_agg:
            kind = m_agg.group(1)
            lb = cur + m_agg.end() - 1
            rb = find_matching(kernel_src, lb, "{", "}")
            if rb < 0:
                break
            body = kernel_src[lb + 1 : rb]
            semi = kernel_src.find(";", rb + 1)
            if semi < 0:
                break
            after = kernel_src[rb + 1 : semi].strip()
            field_sizes = [_field_bytes(stmt) for stmt in body.split(";") if stmt.strip()]
            agg_sz = max(field_sizes, default=0) if kind == "union" else sum(field_sizes)
            for item in after.split(","):
                item = item.strip()
                if not item:
                    continue
                nm = re.match(r"([A-Za-z_]\w*)", item)
                if nm:
                    var_names.append(nm.group(1))
                dims = [int(x) for x in re.findall(r"\[\s*(\d+)\s*\]", item)]
                prod = 1
                for d in dims:
                    prod *= d
                total += agg_sz * prod
            pos = semi + 1
        else:
            semi = kernel_src.find(";", cur)
            if semi < 0:
                break
            stmt = kernel_src[cur:semi]
            total += _field_bytes(stmt)
            m_ty = re.match(r"^\s*(?:const\s+)?(?:unsigned\s+int|[A-Za-z_]\w*)\s+(.+)$", stmt)
            if m_ty:
                for item in m_ty.group(1).split(","):
                    nm = re.match(r"\s*([A-Za-z_]\w*)", item)
                    if nm:
                        var_names.append(nm.group(1))
            pos = semi + 1
    return total, var_names


def find_local_arrays(src: str, min_elements: int = 1) -> List[str]:
    bad: List[str] = []
    decl_pat = re.compile(
        r"(?:^|[;{])\s*(?:const\s+)?(?P<ty>float|double|int|unsigned\s+int|uint\d+_t|int\d+_t|"
        r"half|half2|__half|__half2|float2|float4|uint4|int4|uint2)\s+"
        r"(?P<name>\w+)\s*(?P<dims>(?:\[\s*\d+\s*\])+)\s*(?:=|;)"
    )
    for m in decl_pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        line_end = src.find("\n", m.end())
        line = src[line_start : line_end if line_end >= 0 else len(src)]
        if any(tok in line for tok in ("__shared__", "__constant__", "static", "constexpr", "extern")):
            continue
        dims = [int(x) for x in re.findall(r"\[\s*(\d+)\s*\]", m.group("dims"))]
        prod = 1
        for d in dims:
            prod *= d
        if prod >= min_elements:
            bad.append(f"{m.group('ty')} {m.group('name')}{dims} in: {line.strip()[:120]}")
    return bad


def compile_cached_cpp(
    code: str, tag: str, extra_flags: Sequence[str] = (), include_dirs: Sequence[pathlib.Path] = ()
) -> pathlib.Path:
    key_src = code + "|" + " ".join(extra_flags) + "|" + " ".join(str(p) for p in include_dirs)
    digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if bin_p.exists():
        return bin_p
    src_p.write_text(code, encoding="utf-8")
    cmd = [
        "c++", "-std=c++20", "-O1", "-fno-fast-math", "-ffp-contract=off",
        "-fsanitize=undefined", "-fno-sanitize-recover=all",
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend(extra_flags)
    cmd.extend([str(src_p), "-o", str(bin_p)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise AssertionError(
            f"c++ compile failed for {tag} ({src_p}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return bin_p


# =============================================================================
# Section 2: R1 Static Hygiene, SFU, Non-MUSA Stub & Architecture Audit
# =============================================================================

def verify_non_musa_header_stub(hpp_src: str, tag: str = "x39_non_musa_hpp") -> List[Tuple[str, str]]:
    """Compile musa_fast_dflash2.hpp WITHOUT __MUSA_BUILD__ and verify all 3 new methods
    exist on the #else stub and fail-closed returning false with non-empty err.
    """
    h_dig = hashlib.sha256(hpp_src.encode("utf-8")).hexdigest()[:12]
    priv = BUILD_CACHE / f"hpp_stub_{tag}_{h_dig}"
    priv.mkdir(parents=True, exist_ok=True)
    (priv / "musa_fast_dflash2.hpp").write_text(hpp_src, encoding="utf-8")
    cpp = r'''
#include "musa_fast_dflash2.hpp"
#include <cstdio>
#include <string>
int main() {
    using herd::grouped_moe::MusaFastDflash2;
    if (herd::grouped_moe::musa_fast_dflash2_enabled()) return 10;
    MusaFastDflash2 a, b;
    std::string err;
    if (a.clone_shared_weights_from(b, err) || err.empty()) return 11;
    err.clear();
    if (a.draft_launch(nullptr, 0, 0, 1, 2, nullptr, err) || err.empty()) return 12;
    err.clear();
    int32_t d[7]{}; float p[7]{};
    if (a.draft_finish(2, d, p, err) || err.empty()) return 13;
    err.clear();
    if (a.draft(nullptr, 0, 0, 1, 2, d, p, nullptr, err) || err.empty()) return 14;
    std::printf("NON_MUSA_STUB_OK\n");
    return 0;
}
'''
    try:
        exe = compile_cached_cpp(cpp, f"{tag}_{h_dig}", include_dirs=(priv,))
    except AssertionError as ex:
        return [("R1_NON_MUSA_STUB_COMPILE", str(ex)[:600])]
    res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
    if res.returncode != 0 or "NON_MUSA_STUB_OK" not in res.stdout:
        return [("R1_NON_MUSA_STUB_BEHAVIOR", f"rc={res.returncode} out={res.stdout!r} err={res.stderr!r}")]
    return []


def audit_r1_static(hpp: str, hip: str, check_non_musa_compile: bool = True) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(code: str, msg: str) -> None:
        errs.append((code, msg))

    # 1. Dual-branch header declarations + preserved sync draft().
    c_hpp = strip_comments(hpp)
    if "#if defined(__MUSA_BUILD__)" not in c_hpp and "#if defined __MUSA_BUILD__" not in c_hpp:
        add("R1_HPP_MUSA_GUARD", "musa_fast_dflash2.hpp missing #if defined(__MUSA_BUILD__)")
        musa_part, else_part = c_hpp, ""
    else:
        after_if = re.split(r"#if\s+defined\s*\(?\s*__MUSA_BUILD__\s*\)?", c_hpp, maxsplit=1)[1]
        if "#else" in after_if:
            musa_part, else_part = after_if.split("#else", 1)
        else:
            musa_part, else_part = after_if, ""
            add("R1_HPP_ELSE_MISSING", "musa_fast_dflash2.hpp missing #else non-MUSA branch")

    for mname, mpat in REQUIRED_NEW_METHODS:
        if not re.search(mpat, musa_part):
            add("R1_HPP_METHOD_MISSING", f"musa_fast_dflash2.hpp missing {mname} declaration in MUSA branch")
        if else_part and mname not in else_part:
            add("R1_HPP_ELSE_METHOD_MISSING", f"musa_fast_dflash2.hpp missing {mname} stub in #else branch")
    if not re.search(r"\bbool\s+draft\s*\(", musa_part):
        add("R1_HPP_SYNC_DRAFT_MISSING", "musa_fast_dflash2.hpp lost original sync draft() declaration")

    if check_non_musa_compile and not any(c.startswith("R1_HPP_ELSE") for c, _ in errs):
        errs.extend(verify_non_musa_header_stub(hpp))

    # 2. Full-file MUSA guard & global redlines in musa_fast_dflash2.hip.
    viol = _musa_guard_violations(hip)
    if viol:
        add("R1_HIP_UNGUARDED", f"musa_fast_dflash2.hip lines outside __MUSA_BUILD__ guard: {viol[:8]}")

    clean = strip_comments(hip)
    if re.search(r"\b__shfl\w*\b", clean):
        add("R1_FORBIDDEN_SHFL", "musa_fast_dflash2.hip must not use __shfl*")
    if re.search(r"\binttoptr\b", clean):
        add("R1_FORBIDDEN_INTTOPTR", "musa_fast_dflash2.hip must not use inttoptr")
    giant_arrs = find_local_arrays(clean, min_elements=16)
    if giant_arrs:
        add("R1_GIANT_LOCAL_ARRAY", "; ".join(giant_arrs[:4]))

    # 3. Preserved original 4 kernels & IMMA reuse.
    for ok_k in ORIGINAL_KERNELS:
        if extract_function(clean, ok_k) is None:
            add("R1_ORIG_KERNEL_MISSING", f"original fallback kernel {ok_k} missing")
    if "imma_quant_compact_u8" not in clean or "imma_u8_decode_prequant" not in clean:
        add("R1_IMMA_REUSE_MISSING", "must preserve imma_quant_compact_u8 + imma_u8_decode_prequant reuse")

    # 4. SFU math adoption (herd_musa_fast_math.cuh on fused + hot attn/norm kernels).
    if "herd_musa_fast_math.cuh" not in clean:
        add("R1_SFU_INCLUDE_MISSING", 'musa_fast_dflash2.hip must #include "herd_musa_fast_math.cuh"')
    if "herd::musa_math::" not in clean and "musa_math::" not in clean:
        add("R1_SFU_NAMESPACE_UNUSED", "musa_fast_dflash2.hip must call herd::musa_math::* SFU helpers")
    for hk in SFU_HOT_KERNELS:
        ksrc = extract_function(clean, hk)
        if ksrc is None:
            continue
        if re.search(r"(?<!::)\brsqrtf\s*\(", ksrc):
            add("R1_SFU_RAW_RSQRTF", f"{hk} still calls raw rsqrtf() instead of herd::musa_math::rsqrtf_fast / kInvSqrt128")
        if re.search(r"(?<!::)\b__expf\s*\(", ksrc) or re.search(r"(?<!::)\bexpf\s*\(", ksrc):
            add("R1_SFU_RAW_EXPF", f"{hk} still calls raw __expf()/expf() instead of herd::musa_math::expf_fast / sigmoidf_fast")

    # 5. Env switch structure.
    env_fn = extract_function(clean, ENV_FN)
    if env_fn is None:
        add("R1_ENV_FN_MISSING", f"missing {ENV_FN}()")
    else:
        if f'"{ENV_NAME}"' not in env_fn:
            add("R1_ENV_VAR_MISSING", f"{ENV_FN} missing getenv({ENV_NAME})")
        if "abort" not in env_fn:
            add("R1_ENV_NO_ABORT", f"{ENV_FN} missing std::abort()")
        if "stderr" not in env_fn or ENV_NAME not in env_fn.split("stderr", 1)[-1]:
            add("R1_ENV_STDERR", f"{ENV_FN} stderr diagnostic must name {ENV_NAME}")

    # 6. Four fused Elementwise+Quant kernels strict contract.
    if "0x80808080" not in clean:
        add("R1_ZERO_ROW_PACK_MISSING", "musa_fast_dflash2.hip missing 0x80808080 zero-row quant handling")
    for fk in FUSED_KERNELS:
        ksrc = extract_function(clean, fk)
        if ksrc is None:
            add("R1_FUSED_KERNEL_MISSING", f"missing fused kernel {fk}")
            continue
        hdr = ksrc[: ksrc.find("{") + 1]
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            add("R1_FUSED_LAUNCH_BOUNDS", f"{fk} must use __launch_bounds__(256, 4)")
        if re.search(r"\b__shfl\w*\b", ksrc):
            add("R1_FUSED_SHFL", f"{fk} uses forbidden __shfl*")
        if re.search(r"\batomic\w*\s*\(", ksrc):
            add("R1_FUSED_ATOMIC", f"{fk} uses forbidden atomic*")
        if re.search(r"\binttoptr\b", ksrc):
            add("R1_FUSED_INTTOPTR", f"{fk} uses forbidden inttoptr")
        larr = find_local_arrays(ksrc, min_elements=1)
        if larr:
            add("R1_FUSED_LOCAL_ARRAY", f"{fk} has forbidden thread-local array: {larr[0]}")
        smem_b, _ = parse_shared_decls(ksrc)
        if smem_b <= 0:
            add("R1_FUSED_SMEM_MISSING", f"{fk} missing __shared__ 0-shfl reduction storage")
        elif smem_b > 1280:
            add("R1_FUSED_SMEM_OVER_1280", f"{fk} SMEM {smem_b} B > 1280 B budget")

    # 7. SharedWeights architecture & async draft_launch / draft_finish hygiene.
    if not re.search(r"\bstruct\s+SharedWeights\b", clean):
        add("R1_SHARED_WEIGHTS_STRUCT", "missing struct SharedWeights")
    if not re.search(r"\bstd::shared_ptr\s*<\s*(?:[A-Za-z_]\w*::)*SharedWeights\s*>", clean):
        add("R1_SHARED_PTR_MISSING", "Impl must hold std::shared_ptr<SharedWeights>")

    dl_fn = extract_function(clean, "draft_launch")
    if dl_fn is None:
        add("R1_DRAFT_LAUNCH_MISSING", "missing MusaFastDflash2::draft_launch implementation")
    else:
        if "cudaStreamSynchronize" in dl_fn:
            add("R1_DRAFT_LAUNCH_STREAM_SYNC", "draft_launch must NEVER call cudaStreamSynchronize")
        if "cudaEventSynchronize" in dl_fn:
            add("R1_DRAFT_LAUNCH_EVENT_SYNC", "draft_launch must NEVER call cudaEventSynchronize")
        if "cudaEventRecord" not in dl_fn:
            add("R1_DRAFT_LAUNCH_NO_EVENT_RECORD", "draft_launch must record completion/wait events")
        if "cudaStreamWaitEvent" not in dl_fn:
            add("R1_DRAFT_LAUNCH_NO_WAIT_EVENT", "draft_launch must support cudaStreamWaitEvent(wait_stream)")
        if "cudaMemcpyAsync" not in dl_fn:
            add("R1_DRAFT_LAUNCH_NO_ASYNC_D2H", "draft_launch must use cudaMemcpyAsync for D2H outputs")

    df_fn = extract_function(clean, "draft_finish")
    if df_fn is None:
        add("R1_DRAFT_FINISH_MISSING", "missing MusaFastDflash2::draft_finish implementation")
    else:
        if "cudaEventSynchronize" not in df_fn:
            add("R1_DRAFT_FINISH_NO_EVENT_SYNC", "draft_finish must synchronize ev_done via cudaEventSynchronize")

    cl_fn = extract_function(clean, "clone_shared_weights_from")
    if cl_fn is None:
        add("R1_CLONE_FN_MISSING", "missing MusaFastDflash2::clone_shared_weights_from implementation")

    return errs


# =============================================================================
# Section 3: R2 Fail-Closed Subprocess CCT for HERD_MUSA_FAST_DF2_FUSE_QUANT
# =============================================================================

def run_r2_env_cct(hip_src: str, tag: str = "x39_env") -> List[Tuple[str, str]]:
    clean = strip_comments(hip_src)
    fn = extract_function(clean, ENV_FN)
    if fn is None:
        return [("R2_ENV_FN_MISSING", f"{ENV_FN}() missing in musa_fast_dflash2.hip")]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <cstdint>\n\n"
        + fn
        + "\nint main() {\n"
        + f'    std::printf("VAL=%d\\n", {ENV_FN}() ? 1 : 0);\n'
        + "    return 0;\n}\n"
    )
    exe = compile_cached_cpp(cpp, tag)
    errs: List[Tuple[str, str]] = []
    for label, val, exp in ENV_CCT_ROWS:
        env = dict(os.environ)
        for k in ISOLATED_DF2_ENV_KEYS:
            env.pop(k, None)
        if val is not None:
            env[ENV_NAME] = val
        res = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=15)
        if exp is None:
            aborted = (res.returncode == -signal.SIGABRT) or (res.returncode == 128 + signal.SIGABRT)
            if not aborted:
                errs.append((
                    "R2_INVALID_NOT_ABORTED",
                    f"{label} ({ENV_NAME}={val!r}) expected SIGABRT, got rc={res.returncode} out={res.stdout!r}",
                ))
            elif ENV_NAME not in res.stderr:
                errs.append((
                    "R2_INVALID_STDERR_MISSING_VAR",
                    f"{label} ({val!r}) aborted but stderr did not mention {ENV_NAME}: {res.stderr!r}",
                ))
        else:
            if res.returncode != 0 or f"VAL={exp}" not in res.stdout:
                errs.append((
                    "R2_VALUE_MISMATCH",
                    f"{label} ({val!r}) expected VAL={exp}, got rc={res.returncode} out={res.stdout!r} err={res.stderr!r}",
                ))
    return errs


# =============================================================================
# Section 4: R3 256-Fiber CPU Simulator + Signature Adapter + 0xA5 + mprotect
# =============================================================================

FIBER_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <math.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#include "herd_musa_fast_math.cuh"

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static
#define __expf(x) ::expf(x)

struct float4 { float x, y, z, w; };
struct uint4  { uint32_t x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
static inline uint4  make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
#define rsqrtf(x) (1.0f / ::sqrtf(x))
static inline int __float2int_rn(float x) { return int(::nearbyintf(x)); }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 gridDim{1, 1, 1};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CtaRuntime {
    static constexpr int kMaxThreads = 256;
    static constexpr size_t kStackBytes = 128u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kMaxThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kMaxThreads]{};
    int cur_tid = -1;
    int n_threads = 256;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_barriers = 0;
    int order_mode = 0;
    bool need_smem_poison = true;
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kMaxThreads) * kStackBytes) {}

    bool claim_smem_poison() {
        if (need_smem_poison) {
            need_smem_poison = false;
            return true;
        }
        return false;
    }

    void barrier() {
        ++arrived_in_epoch;
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure("swapcontext_failed_at_barrier");
        }
    }

    static void fiber_trampoline() {
        auto* rt = g_cta;
        try {
            rt->body();
        } catch (...) {
            if (!rt->err) rt->err = std::current_exception();
        }
        rt->finished[rt->cur_tid] = true;
        ++rt->finished_count;
        setcontext(&rt->main_ctx);
    }

    int run(dim3 bidx, std::function<void()> fn, int nthr = 256, int mode = 0) {
        blockIdx = bidx;
        n_threads = nthr;
        order_mode = mode;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_barriers = 0;
        need_smem_poison = true;
        for (int t = 0; t < kMaxThreads; ++t) finished[t] = false;
        for (int t = 0; t < n_threads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        while (finished_count < n_threads) {
            const int active_start = n_threads - finished_count;
            arrived_in_epoch = 0;
            for (int ii = 0; ii < n_threads; ++ii) {
                int t;
                if (order_mode == 0) t = ii;
                else if (order_mode == 1) t = n_threads - 1 - ii;
                else if (order_mode == 2) t = (ii * 137 + 73) % n_threads;
                else t = (ii & 1) ? (n_threads - 1 - (ii >> 1)) : (ii >> 1);
                if (finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    auto e = err;
                    g_cta = nullptr;
                    try { std::rethrow_exception(e); }
                    catch (const std::exception& ex) {
                        throw FiberFailure(std::string("kernel_exception: ") + ex.what());
                    }
                }
            }
            if (finished_count == n_threads) break;
            const int finished_during = active_start - (n_threads - finished_count);
            if (finished_during != 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != active_start) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            ++total_barriers;
        }
        g_cta = nullptr;
        return total_barriers;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }

struct GuardedBuf {
    void* map_base = nullptr;
    size_t map_len = 0;
    void* ptr = nullptr;
    size_t bytes = 0;

    GuardedBuf(size_t nbytes, bool lead_guard) : bytes(nbytes) {
        const size_t ps = size_t(::sysconf(_SC_PAGESIZE));
        const size_t data_pages = (std::max<size_t>(nbytes, 16u) + ps - 1u) / ps;
        map_len = (data_pages + 1u) * ps;
        map_base = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) throw std::runtime_error("mmap failed");
        uint8_t* b = static_cast<uint8_t*>(map_base);
        if (lead_guard) {
            if (::mprotect(b, ps, PROT_NONE) != 0) throw std::runtime_error("mprotect lead failed");
            ptr = b + ps;
        } else {
            if (::mprotect(b + data_pages * ps, ps, PROT_NONE) != 0) throw std::runtime_error("mprotect tail failed");
            const size_t aligned = (nbytes + 15u) & ~size_t(15u);
            ptr = b + data_pages * ps - aligned;
        }
        std::memset(ptr, 0, nbytes);
    }
    ~GuardedBuf() {
        if (map_base && map_base != MAP_FAILED) ::munmap(map_base, map_len);
    }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
    template <class T> T* as() { return static_cast<T*>(ptr); }
};
'''


def _parse_kernel_params(ksrc: str, kname: str) -> List[Tuple[str, str]]:
    """Parse (normalized_type, param_name) pairs from a kernel definition."""
    m = re.search(rf"\b{re.escape(kname)}\s*\(", ksrc)
    if not m:
        raise ValueError(f"cannot locate parameter list of {kname}")
    lp = m.end() - 1
    rp = find_matching(ksrc, lp, "(", ")")
    if rp < 0:
        raise ValueError(f"unmatched '(' in {kname}")
    plist = ksrc[lp + 1 : rp].strip()
    if not plist:
        return []
    out: List[Tuple[str, str]] = []
    for raw in plist.split(","):
        p = raw.split("=", 1)[0].strip()
        p = re.sub(r"\b__restrict__\b|\b__restrict\b|\brestrict\b", "", p)
        p = re.sub(r"\s+", " ", p).strip()
        # Separate trailing identifier name from type.
        mp = re.match(r"^(.*?)([A-Za-z_]\w*)$", p)
        if not mp:
            raise ValueError(f"unparseable param {raw!r} in {kname}")
        ty = re.sub(r"\s*\*\s*", "*", mp.group(1)).strip()
        nm = mp.group(2).strip()
        out.append((ty, nm))
    return out


def _build_kernel_adapters(ksrcs: Dict[str, str]) -> str:
    """Generate thin C++ wrapper functions adapting any valid parameter ordering of the 4 fused kernels."""
    lines: List[str] = ["// --- Dynamic Signature Adapters (eliminates param-order false positives) ---"]

    def dim_expr(ksrc: str) -> str:
        return "dim3(0u, unsigned(r), 0u)" if "blockIdx.y" in ksrc else "dim3(unsigned(r), 0u, 0u)"

    # 1. rms_norm_quant
    k1 = "fast_df2_rms_norm_quant_u8_kernel"
    p1 = _parse_kernel_params(ksrcs[k1], k1)
    cf_idx, mf_idx, u32_idx = 0, 0, 0
    cf_pool = ["h", "gamma"]
    args1: List[str] = []
    for ty, nm in p1:
        lo = nm.lower()
        if ty == "const float*":
            args1.append(cf_pool[cf_idx]); cf_idx += 1
        elif ty == "float*":
            if "sc" in lo:
                args1.append("x_scales")
            elif "xn" in lo or "out" in lo or "y" in lo:
                args1.append("xn")
            else:
                args1.append(["xn", "x_scales"][mf_idx]); mf_idx += 1
        elif ty in ("uint32_t*", "unsigned int*", "unsigned*"):
            if "sum" in lo:
                args1.append("x_sums")
            elif "u32" in lo or "code" in lo or "q" in lo or "out" in lo:
                args1.append("x_u32")
            else:
                args1.append(["x_u32", "x_sums"][u32_idx]); u32_idx += 1
        elif ty == "int":
            args1.append("rows" if "row" in lo or lo == "b" else "n")
        elif ty == "float":
            args1.append("eps")
        else:
            raise ValueError(f"unsupported param ({ty}, {nm}) in {k1}")
    lines.append(
        "static inline dim3 call_rms_norm_quant(int r, const float* h, const float* gamma, float* xn, "
        "uint32_t* x_u32, float* x_scales, uint32_t* x_sums, int n, float eps, int rows) {\n"
        f"    (void)rows;\n    {k1}({', '.join(args1)});\n    return {dim_expr(ksrcs[k1])};\n}}"
    )
    lines.append(f"static inline dim3 dim_rms_norm_quant(int r) {{ return {dim_expr(ksrcs[k1])}; }}")

    # 2. conv_prepare_quant
    k2 = "fast_df2_conv_prepare_quant_u8_kernel"
    p2 = _parse_kernel_params(ksrcs[k2], k2)
    n_mf2 = sum(1 for ty, _ in p2 if ty == "float*")
    cf2, mf2, u2, i2 = 0, 0, 0, 0
    args2: List[str] = []
    for ty, nm in p2:
        lo = nm.lower()
        if ty == "const float*":
            args2.append(["x", "dyn", "base"][cf2]); cf2 += 1
        elif ty == "float*":
            if n_mf2 == 1:
                args2.append("x_scales")
            else:
                args2.append("x_scales" if "sc" in lo else (["xc_opt", "x_scales"][mf2]))
                mf2 += 1
        elif ty in ("uint32_t*", "unsigned int*", "unsigned*"):
            args2.append("x_sums" if "sum" in lo else (["x_u32", "x_sums"][u2]))
            u2 += 1
        elif ty == "int":
            if "stride" in lo:
                args2.append("dyn_stride")
            elif "group" in lo or lo == "g":
                args2.append("group")
            elif "row" in lo or lo == "b":
                args2.append("rows")
            elif "dim" in lo or lo == "n" or lo == "h":
                args2.append("h_dim")
            else:
                args2.append(["dyn_stride", "h_dim", "group", "rows"][i2]); i2 += 1
        else:
            raise ValueError(f"unsupported param ({ty}, {nm}) in {k2}")
    lines.append(
        "static inline void call_conv_prepare_quant(const float* x, const float* dyn, int dyn_stride, "
        "const float* base, float* xc_opt, uint32_t* x_u32, float* x_scales, uint32_t* x_sums, "
        "int h_dim, int group, int rows) {\n"
        f"    (void)xc_opt; (void)rows;\n    {k2}({', '.join(args2)});\n}}"
    )
    lines.append(f"static inline dim3 dim_conv_prepare_quant(int r) {{ return {dim_expr(ksrcs[k2])}; }}")

    # 3. conv_res_rms_quant
    k3 = "fast_df2_conv_res_rms_quant_u8_kernel"
    p3 = _parse_kernel_params(ksrcs[k3], k3)
    cf3, mf3, u3, i3 = 0, 0, 0, 0
    args3: List[str] = []
    for ty, nm in p3:
        lo = nm.lower()
        if ty == "const float*":
            args3.append(["x", "dyn", "base", "gamma"][cf3]); cf3 += 1
        elif ty == "float*":
            if "sc" in lo:
                args3.append("x_scales")
            elif lo == "h":
                args3.append("h")
            elif "out" in lo or "xn" in lo:
                args3.append("out")
            else:
                args3.append(["h", "out", "x_scales"][mf3]); mf3 += 1
        elif ty in ("uint32_t*", "unsigned int*", "unsigned*"):
            args3.append("x_sums" if "sum" in lo else (["x_u32", "x_sums"][u3]))
            u3 += 1
        elif ty == "int":
            if "stride" in lo:
                args3.append("dyn_stride")
            elif "group" in lo or lo == "g":
                args3.append("group")
            elif "row" in lo or lo == "b":
                args3.append("rows")
            elif "dim" in lo or lo == "n":
                args3.append("h_dim")
            else:
                args3.append(["dyn_stride", "h_dim", "group", "rows"][i3]); i3 += 1
        elif ty == "float":
            args3.append("eps")
        else:
            raise ValueError(f"unsupported param ({ty}, {nm}) in {k3}")
    lines.append(
        "static inline void call_conv_res_rms_quant(const float* x, const float* dyn, int dyn_stride, "
        "const float* base, float* h, const float* gamma, float* out, "
        "uint32_t* x_u32, float* x_scales, uint32_t* x_sums, int h_dim, int group, float eps, int rows) {\n"
        f"    (void)rows;\n    {k3}({', '.join(args3)});\n}}"
    )
    lines.append(f"static inline dim3 dim_conv_res_rms_quant(int r) {{ return {dim_expr(ksrcs[k3])}; }}")

    # 4. swiglu_quant
    k4 = "fast_df2_swiglu_quant_u8_kernel"
    p4 = _parse_kernel_params(ksrcs[k4], k4)
    n_mf4 = sum(1 for ty, _ in p4 if ty == "float*")
    has_rows_4 = sum(1 for ty, _ in p4 if ty == "int") >= 2
    mf4, u4, i4 = 0, 0, 0
    args4: List[str] = []
    for ty, nm in p4:
        lo = nm.lower()
        if ty == "const float*":
            args4.append("gu")
        elif ty == "float*":
            if n_mf4 == 1:
                args4.append("x_scales")
            else:
                args4.append("x_scales" if "sc" in lo else (["swi_opt", "x_scales"][mf4]))
                mf4 += 1
        elif ty in ("uint32_t*", "unsigned int*", "unsigned*"):
            args4.append("x_sums" if "sum" in lo else (["x_u32", "x_sums"][u4]))
            u4 += 1
        elif ty == "int":
            if "row" in lo or lo == "b":
                args4.append("rows")
            elif "inter" in lo or lo == "i" or lo == "n" or "dim" in lo:
                args4.append("inter")
            else:
                args4.append(["inter", "rows"][i4]); i4 += 1
        else:
            raise ValueError(f"unsupported param ({ty}, {nm}) in {k4}")
    lines.append(
        f"static constexpr bool kSwigluHasRowsParam = {'true' if has_rows_4 else 'false'};\n"
        "static inline void call_swiglu_quant(const float* gu, float* swi_opt, uint32_t* x_u32, "
        "float* x_scales, uint32_t* x_sums, int inter, int rows) {\n"
        f"    (void)swi_opt; (void)rows;\n    {k4}({', '.join(args4)});\n}}"
    )
    lines.append(f"static inline dim3 dim_swiglu_quant(int r) {{ return {dim_expr(ksrcs[k4])}; }}")
    return "\n".join(lines) + "\n"


FIBER_TEST_MAIN = r'''
static uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void ref_quant_row(const float* row, int dim, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < dim; ++i) amax = fmaxf(amax, fabsf(row[i]));
    if (!(amax > 0.0f)) {
        out_sc = 0.0f;
        for (int i = 0; i < (dim >> 2); ++i) out_u32[i] = 0x80808080u;
        out_su = uint32_t(dim) * 128u;
        return;
    }
    out_sc = amax * (1.0f / 127.0f);
    const float inv = 127.0f / amax;
    uint32_t sum = 0u;
    for (int i = 0; i < (dim >> 2); ++i) {
        uint32_t word = 0u;
        for (int k = 0; k < 4; ++k) {
            int q = int(::nearbyintf(row[i * 4 + k] * inv));
            q = std::max(-127, std::min(127, q));
            const uint32_t u = uint32_t(q + 128);
            sum += u;
            word |= (u << (8 * k));
        }
        out_u32[i] = word;
    }
    out_su = sum;
}

static void assert_quant_exact(const char* tag, int row, int dim,
                               const uint32_t* got_u32, float got_sc, uint32_t got_su,
                               const uint32_t* ref_u32, float ref_sc, uint32_t ref_su) {
    if (fbits(got_sc) != fbits(ref_sc)) {
        std::fprintf(stderr, "FAIL %s row=%d scale mismatch: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                     tag, row, got_sc, fbits(got_sc), ref_sc, fbits(ref_sc));
        std::exit(1);
    }
    if (got_su != ref_su) {
        std::fprintf(stderr, "FAIL %s row=%d x_sums mismatch: got=%u ref=%u\n", tag, row, got_su, ref_su);
        std::exit(1);
    }
    for (int i = 0; i < (dim >> 2); ++i) {
        if (got_u32[i] != ref_u32[i]) {
            std::fprintf(stderr, "FAIL %s row=%d x_u32[%d] mismatch: got=0x%08x ref=0x%08x\n",
                         tag, row, i, got_u32[i], ref_u32[i]);
            std::exit(1);
        }
    }
}

enum class Pattern { Random, ZeroRow, AllNeg, Extreme, Impulse, SwigluSat };

static std::vector<float> gen_vec(size_t n, uint32_t seed, Pattern pat) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::vector<float> v(n, 0.0f);
    if (pat == Pattern::ZeroRow) return v;
    for (size_t i = 0; i < n; ++i) {
        if (pat == Pattern::Random) v[i] = dist(rng);
        else if (pat == Pattern::AllNeg) v[i] = -std::fabs(dist(rng)) - 0.05f;
        else if (pat == Pattern::Extreme) v[i] = ((i & 1u) ? 1.0f : -1.0f) * ((i % 7 == 0) ? 1e4f : 1e-3f);
        else if (pat == Pattern::Impulse) v[i] = (i == (seed % n)) ? -42.5f : 0.0f;
        else if (pat == Pattern::SwigluSat) {
            const int m = int(i % 8u);
            v[i] = (m == 0) ? 0.0f : (m == 1) ? 100.0f : (m == 2) ? -100.0f : (m == 3) ? 80.0f
                 : (m == 4) ? -80.0f : (m == 5) ? -2.25f : (m == 6) ? 1.75f : 0.5f;
        }
    }
    return v;
}

int main() {
    CtaRuntime rt;
    constexpr int B = 8;
    constexpr int N = 2048;
    constexpr int I = 6144;
    constexpr int G = 16;
    constexpr int DYN_STRIDE = 512;
    constexpr float EPS = 1e-6f;

    // 1. fast_df2_rms_norm_quant_u8_kernel: 8 rows across patterns + 4 schedules + SMEM poison + tail mprotect
    {
        const Pattern row_pats[B] = {
            Pattern::ZeroRow, Pattern::Random, Pattern::AllNeg, Pattern::Extreme,
            Pattern::Impulse, Pattern::Random, Pattern::AllNeg, Pattern::Random,
        };
        GuardedBuf h_buf(size_t(B) * N * sizeof(float), false);
        GuardedBuf g_buf(size_t(N) * sizeof(float), false);
        GuardedBuf xn_buf(size_t(B) * N * sizeof(float), false);
        GuardedBuf xu_buf(size_t(B) * (N >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(size_t(B) * sizeof(float), false);
        GuardedBuf xsu_buf(size_t(B) * sizeof(uint32_t), false);

        auto gvec = gen_vec(N, 101u, Pattern::Random);
        std::memcpy(g_buf.ptr, gvec.data(), size_t(N) * sizeof(float));
        for (int r = 0; r < B; ++r) {
            auto rv = gen_vec(N, 200u + uint32_t(r), row_pats[r]);
            std::memcpy(h_buf.as<float>() + size_t(r) * N, rv.data(), size_t(N) * sizeof(float));
        }
        std::memset(xn_buf.ptr, 0x5A, size_t(B) * N * sizeof(float));
        std::memset(xu_buf.ptr, 0x5A, size_t(B) * (N >> 2) * sizeof(uint32_t));
        std::memset(xsc_buf.ptr, 0x5A, size_t(B) * sizeof(float));
        std::memset(xsu_buf.ptr, 0x5A, size_t(B) * sizeof(uint32_t));

        for (int r = 0; r < B; ++r) {
            rt.run(dim_rms_norm_quant(r), [&]() {
                call_rms_norm_quant(r, h_buf.as<float>(), g_buf.as<float>(), xn_buf.as<float>(),
                                    xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                    N, EPS, B);
            }, 256, r & 3);

            const float* hr = h_buf.as<float>() + size_t(r) * N;
            const float* xnr = xn_buf.as<float>() + size_t(r) * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) ss += double(hr[c]) * double(hr[c]);
            const double sc_ref = 1.0 / std::sqrt(ss / double(N) + double(EPS));
            for (int c = 0; c < N; ++c) {
                const float ref_v = float(double(hr[c]) * sc_ref * double(gvec[size_t(c)]));
                const float tol = std::max(1e-5f, std::fabs(ref_v) * 2e-5f);
                if (std::fabs(xnr[c] - ref_v) > tol || std::isnan(xnr[c])) {
                    std::fprintf(stderr, "FAIL rms_norm_quant row=%d c=%d xn=%.9g ref=%.9g\n", r, c, xnr[c], ref_v);
                    return 1;
                }
            }
            std::vector<uint32_t> ref_u(N >> 2);
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_quant_row(xnr, N, ref_u.data(), ref_sc, ref_su);
            assert_quant_exact("rms_norm_quant", r, N,
                               xu_buf.as<uint32_t>() + size_t(r) * (N >> 2),
                               xsc_buf.as<float>()[r], xsu_buf.as<uint32_t>()[r],
                               ref_u.data(), ref_sc, ref_su);
        }
        // Determinism across all 4 thread schedules on row 1.
        std::vector<uint32_t> snap_u(N >> 2);
        std::memcpy(snap_u.data(), xu_buf.as<uint32_t>() + (N >> 2), (N >> 2) * sizeof(uint32_t));
        const float snap_sc = xsc_buf.as<float>()[1];
        const uint32_t snap_su = xsu_buf.as<uint32_t>()[1];
        for (int sched = 0; sched < 4; ++sched) {
            rt.run(dim_rms_norm_quant(1), [&]() {
                call_rms_norm_quant(1, h_buf.as<float>(), g_buf.as<float>(), xn_buf.as<float>(),
                                    xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                    N, EPS, B);
            }, 256, sched);
            assert_quant_exact("rms_norm_quant_sched_det", 1, N,
                               xu_buf.as<uint32_t>() + (N >> 2),
                               xsc_buf.as<float>()[1], xsu_buf.as<uint32_t>()[1],
                               snap_u.data(), snap_sc, snap_su);
        }
    }

    // 2. fast_df2_conv_prepare_quant_u8_kernel: leading & trailing mprotect guards (b==0 traps x[-N]!)
    for (int guard_side = 0; guard_side < 2; ++guard_side) {
        const bool lead_guard = (guard_side == 0);
        GuardedBuf x_buf(size_t(B) * N * sizeof(float), lead_guard);
        GuardedBuf dyn_buf(size_t(B) * DYN_STRIDE * sizeof(float), lead_guard);
        GuardedBuf base_buf(size_t(2) * N * sizeof(float), lead_guard);
        GuardedBuf xc_opt(size_t(B) * N * sizeof(float), false);
        GuardedBuf xu_buf(size_t(B) * (N >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(size_t(B) * sizeof(float), false);
        GuardedBuf xsu_buf(size_t(B) * sizeof(uint32_t), false);

        auto base_v = gen_vec(size_t(2) * N, 301u, Pattern::Random);
        auto dyn_v = gen_vec(size_t(B) * DYN_STRIDE, 302u, Pattern::Random);
        std::memcpy(base_buf.ptr, base_v.data(), base_v.size() * sizeof(float));
        std::memcpy(dyn_buf.ptr, dyn_v.data(), dyn_v.size() * sizeof(float));
        for (int r = 0; r < B; ++r) {
            Pattern p = (r == 4 || r == 5) ? Pattern::ZeroRow : (r == 7 ? Pattern::AllNeg : Pattern::Random);
            auto rv = gen_vec(N, 400u + uint32_t(r), p);
            std::memcpy(x_buf.as<float>() + size_t(r) * N, rv.data(), size_t(N) * sizeof(float));
        }

        const int test_rows[] = {0, 1, 2, 5, 7};
        for (int b : test_rows) {
            rt.run(dim_conv_prepare_quant(b), [&]() {
                call_conv_prepare_quant(x_buf.as<float>(), dyn_buf.as<float>(), DYN_STRIDE,
                                        base_buf.as<float>(), xc_opt.as<float>(),
                                        xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                        N, G, B);
            }, 256, (b + guard_side) & 3);

            std::vector<float> ref_xc(N, 0.0f);
            const int groups = N / G;
            for (int c = 0; c < N; ++c) {
                float acc = 0.0f;
                for (int o = 0; o < 2; ++o) {
                    if (b - o < 0) continue;
                    const float k = base_v[size_t(o * N + c)] +
                                    dyn_v[size_t(b) * DYN_STRIDE + size_t(o * groups + c / G)];
                    acc = std::fmaf(k, x_buf.as<float>()[size_t(b - o) * N + size_t(c)], acc);
                }
                ref_xc[size_t(c)] = acc;
            }
            std::vector<uint32_t> ref_u(N >> 2);
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_quant_row(ref_xc.data(), N, ref_u.data(), ref_sc, ref_su);
            assert_quant_exact(lead_guard ? "conv_prep_lead" : "conv_prep_tail", b, N,
                               xu_buf.as<uint32_t>() + size_t(b) * (N >> 2),
                               xsc_buf.as<float>()[b], xsu_buf.as<uint32_t>()[b],
                               ref_u.data(), ref_sc, ref_su);
        }
    }

    // 3. fast_df2_conv_res_rms_quant_u8_kernel: dyn_half trap + b==0 lead guard + in-place h 0-ULP + exact quant
    {
        GuardedBuf x_buf(size_t(B) * N * sizeof(float), true);
        GuardedBuf dyn_buf(size_t(B) * DYN_STRIDE * sizeof(float), false);
        GuardedBuf base_buf(size_t(2) * N * sizeof(float), false);
        GuardedBuf h_buf(size_t(B) * N * sizeof(float), false);
        GuardedBuf g_buf(size_t(N) * sizeof(float), false);
        GuardedBuf out_buf(size_t(B) * N * sizeof(float), false);
        GuardedBuf xu_buf(size_t(B) * (N >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(size_t(B) * sizeof(float), false);
        GuardedBuf xsu_buf(size_t(B) * sizeof(uint32_t), false);

        auto base_v = gen_vec(size_t(2) * N, 501u, Pattern::Random);
        auto dyn_v = gen_vec(size_t(B) * DYN_STRIDE, 502u, Pattern::Random);
        // Poison first half of dyn with 100.0f so forgetting dyn_half offset fails loudly!
        for (int r = 0; r < B; ++r) {
            for (int c = 0; c < DYN_STRIDE / 2; ++c) dyn_v[size_t(r) * DYN_STRIDE + size_t(c)] = 100.0f;
        }
        auto gvec = gen_vec(N, 503u, Pattern::Random);
        std::memcpy(base_buf.ptr, base_v.data(), base_v.size() * sizeof(float));
        std::memcpy(dyn_buf.ptr, dyn_v.data(), dyn_v.size() * sizeof(float));
        std::memcpy(g_buf.ptr, gvec.data(), gvec.size() * sizeof(float));

        std::vector<float> h_init(size_t(B) * N, 0.0f);
        for (int r = 0; r < B; ++r) {
            Pattern px = (r == 3 || r == 4) ? Pattern::ZeroRow : Pattern::Random;
            Pattern ph = (r == 4) ? Pattern::ZeroRow : (r == 7 ? Pattern::AllNeg : Pattern::Random);
            auto rx = gen_vec(N, 600u + uint32_t(r), px);
            auto rh = gen_vec(N, 700u + uint32_t(r), ph);
            std::memcpy(x_buf.as<float>() + size_t(r) * N, rx.data(), size_t(N) * sizeof(float));
            std::memcpy(h_init.data() + size_t(r) * N, rh.data(), size_t(N) * sizeof(float));
        }
        std::memcpy(h_buf.ptr, h_init.data(), h_init.size() * sizeof(float));

        const int test_rows[] = {0, 1, 4, 7};
        for (int b : test_rows) {
            rt.run(dim_conv_res_rms_quant(b), [&]() {
                call_conv_res_rms_quant(x_buf.as<float>(), dyn_buf.as<float>(), DYN_STRIDE,
                                        base_buf.as<float>(), h_buf.as<float>(), g_buf.as<float>(),
                                        out_buf.as<float>(), xu_buf.as<uint32_t>(), xsc_buf.as<float>(),
                                        xsu_buf.as<uint32_t>(), N, G, EPS, B);
            }, 256, b & 3);

            const int groups = N / G;
            const int dyn_half = DYN_STRIDE >> 1;
            const float* hr = h_buf.as<float>() + size_t(b) * N;
            const float* outr = out_buf.as<float>() + size_t(b) * N;
            double ss = 0.0;
            for (int c = 0; c < N; ++c) {
                float acc = 0.0f;
                for (int o = 0; o < 2; ++o) {
                    if (b - o < 0) continue;
                    const float k = base_v[size_t(o * N + c)] +
                                    dyn_v[size_t(b) * DYN_STRIDE + size_t(dyn_half + o * groups + c / G)];
                    acc = std::fmaf(k, x_buf.as<float>()[size_t(b - o) * N + size_t(c)], acc);
                }
                const float ref_hv = h_init[size_t(b) * N + size_t(c)] + acc;
                if (fbits(hr[c]) != fbits(ref_hv)) {
                    std::fprintf(stderr, "FAIL conv_res_rms_quant in-place h mismatch b=%d c=%d got=%.9g ref=%.9g\n",
                                 b, c, hr[c], ref_hv);
                    return 1;
                }
                ss += double(ref_hv) * double(ref_hv);
            }
            const double sc_ref = 1.0 / std::sqrt(ss / double(N) + double(EPS));
            for (int c = 0; c < N; ++c) {
                const float ref_out = float(double(hr[c]) * sc_ref * double(gvec[size_t(c)]));
                const float tol = std::max(1e-5f, std::fabs(ref_out) * 2e-5f);
                if (std::fabs(outr[c] - ref_out) > tol || std::isnan(outr[c])) {
                    std::fprintf(stderr, "FAIL conv_res_rms_quant out mismatch b=%d c=%d got=%.9g ref=%.9g\n",
                                 b, c, outr[c], ref_out);
                    return 1;
                }
            }
            std::vector<uint32_t> ref_u(N >> 2);
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_quant_row(outr, N, ref_u.data(), ref_sc, ref_su);
            assert_quant_exact("conv_res_rms_quant", b, N,
                               xu_buf.as<uint32_t>() + size_t(b) * (N >> 2),
                               xsc_buf.as<float>()[b], xsu_buf.as<uint32_t>()[b],
                               ref_u.data(), ref_sc, ref_su);
        }
    }

    // 4. fast_df2_swiglu_quant_u8_kernel: I=6144, ZeroRow, SwigluSat(+-100), AllNeg, Extreme, OOB CTA guard
    {
        GuardedBuf gu_buf(size_t(B) * size_t(2 * I) * sizeof(float), false);
        GuardedBuf swi_opt(size_t(B) * size_t(I) * sizeof(float), false);
        GuardedBuf xu_buf(size_t(B) * (I >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(size_t(B) * sizeof(float), false);
        GuardedBuf xsu_buf(size_t(B) * sizeof(uint32_t), false);

        const Pattern pats[B] = {
            Pattern::ZeroRow, Pattern::SwigluSat, Pattern::Random, Pattern::AllNeg,
            Pattern::Extreme, Pattern::Impulse, Pattern::Random, Pattern::SwigluSat,
        };
        for (int r = 0; r < B; ++r) {
            auto rg = gen_vec(I, 800u + uint32_t(r), pats[r]);
            auto ru = gen_vec(I, 900u + uint32_t(r), (r == 5) ? Pattern::Random : pats[r]);
            if (pats[r] == Pattern::Impulse) ru[805u % I] = 2.0f;
            std::memcpy(gu_buf.as<float>() + size_t(r) * size_t(2 * I), rg.data(), size_t(I) * sizeof(float));
            std::memcpy(gu_buf.as<float>() + size_t(r) * size_t(2 * I) + I, ru.data(), size_t(I) * sizeof(float));
        }

        for (int b = 0; b < B; ++b) {
            rt.run(dim_swiglu_quant(b), [&]() {
                call_swiglu_quant(gu_buf.as<float>(), swi_opt.as<float>(),
                                  xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                  I, B);
            }, 256, b & 3);

            const float* row = gu_buf.as<float>() + size_t(b) * size_t(2 * I);
            std::vector<float> ref_a(I), ref_b(I);
            for (int i = 0; i < I; ++i) {
                const float g = row[i];
                const float u = row[I + i];
                ref_a[size_t(i)] = (g * (1.0f / (1.0f + ::expf(-g)))) * u;
                ref_b[size_t(i)] = (g / (1.0f + ::expf(-g))) * u;
            }
            std::vector<uint32_t> ua(I >> 2), ub(I >> 2);
            float sca = 0.0f, scb = 0.0f;
            uint32_t sua = 0u, sub = 0u;
            ref_quant_row(ref_a.data(), I, ua.data(), sca, sua);
            ref_quant_row(ref_b.data(), I, ub.data(), scb, sub);

            const uint32_t* got_u = xu_buf.as<uint32_t>() + size_t(b) * (I >> 2);
            const float got_sc = xsc_buf.as<float>()[b];
            const uint32_t got_su = xsu_buf.as<uint32_t>()[b];
            const bool match_a = (fbits(got_sc) == fbits(sca) && got_su == sua &&
                                  std::memcmp(got_u, ua.data(), size_t(I >> 2) * 4u) == 0);
            const bool match_b = (fbits(got_sc) == fbits(scb) && got_su == sub &&
                                  std::memcmp(got_u, ub.data(), size_t(I >> 2) * 4u) == 0);
            if (!match_a && !match_b) {
                assert_quant_exact("swiglu_quant", b, I, got_u, got_sc, got_su, ua.data(), sca, sua);
            }
        }
        if constexpr (kSwigluHasRowsParam) {
            rt.run(dim_swiglu_quant(B), [&]() {
                call_swiglu_quant(gu_buf.as<float>(), swi_opt.as<float>(),
                                  xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                  I, B);
            }, 256, 2);
        }
    }

    // 5. Adversarial Witness: h != 0 with gamma == 0 (RMS != 0, post-norm row == 0)
    //    Catches lazy `nz = (tot_ss > 0.0f)` shortcut that would divide by row_amax == 0!
    {
        GuardedBuf h_buf(size_t(N) * sizeof(float), false);
        GuardedBuf g_buf(size_t(N) * sizeof(float), false);
        GuardedBuf xn_buf(size_t(N) * sizeof(float), false);
        GuardedBuf xu_buf(size_t(N >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(sizeof(float), false);
        GuardedBuf xsu_buf(sizeof(uint32_t), false);
        auto hv = gen_vec(N, 1234u, Pattern::Random);
        std::memcpy(h_buf.ptr, hv.data(), size_t(N) * sizeof(float));
        std::memset(g_buf.ptr, 0, size_t(N) * sizeof(float));
        std::memset(xu_buf.ptr, 0x5A, size_t(N >> 2) * sizeof(uint32_t));
        rt.run(dim_rms_norm_quant(0), [&]() {
            call_rms_norm_quant(0, h_buf.as<float>(), g_buf.as<float>(), xn_buf.as<float>(),
                                xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                N, EPS, 1);
        }, 256, 3);
        std::vector<uint32_t> ref_u(N >> 2, 0x80808080u);
        assert_quant_exact("rms_norm_quant_gamma_zero", 0, N,
                           xu_buf.as<uint32_t>(), xsc_buf.as<float>()[0], xsu_buf.as<uint32_t>()[0],
                           ref_u.data(), 0.0f, uint32_t(N) * 128u);
    }

    // 6. Adversarial Witness: Half-way RTNE tie boundaries (+-0.5, +-1.5, +-126.5, +-127.0)
    //    + tiny non-zero row (1e-20f) verifying no false zero-row classification.
    {
        GuardedBuf h_buf(size_t(2) * N * sizeof(float), false);
        GuardedBuf g_buf(size_t(N) * sizeof(float), false);
        GuardedBuf xn_buf(size_t(2) * N * sizeof(float), false);
        GuardedBuf xu_buf(size_t(2) * (N >> 2) * sizeof(uint32_t), false);
        GuardedBuf xsc_buf(size_t(2) * sizeof(float), false);
        GuardedBuf xsu_buf(size_t(2) * sizeof(uint32_t), false);
        // gamma = 1.0 so xn preserves exact tie ratios.
        for (int c = 0; c < N; ++c) g_buf.as<float>()[c] = 1.0f;
        const float tie_vals[16] = {
            127.0f, -127.0f, 126.5f, -126.5f, 125.5f, -125.5f, 2.5f, -2.5f,
            1.5f, -1.5f, 0.5f, -0.5f, 0.4999f, -0.4999f, 63.5f, -63.5f,
        };
        for (int c = 0; c < N; ++c) {
            h_buf.as<float>()[c] = tie_vals[c & 15];
            h_buf.as<float>()[N + c] = (c & 1) ? 1e-20f : -1e-20f;
        }
        for (int r = 0; r < 2; ++r) {
            rt.run(dim_rms_norm_quant(r), [&]() {
                call_rms_norm_quant(r, h_buf.as<float>(), g_buf.as<float>(), xn_buf.as<float>(),
                                    xu_buf.as<uint32_t>(), xsc_buf.as<float>(), xsu_buf.as<uint32_t>(),
                                    N, EPS, 2);
            }, 256, r + 1);
            const float* xnr = xn_buf.as<float>() + size_t(r) * N;
            std::vector<uint32_t> ref_u(N >> 2);
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_quant_row(xnr, N, ref_u.data(), ref_sc, ref_su);
            if (r == 1 && !(ref_sc > 0.0f)) {
                std::fprintf(stderr, "FAIL tiny non-zero row collapsed to zero scale\n");
                return 1;
            }
            assert_quant_exact(r == 0 ? "rms_rtne_ties" : "rms_tiny_nonzero", r, N,
                               xu_buf.as<uint32_t>() + size_t(r) * (N >> 2),
                               xsc_buf.as<float>()[r], xsu_buf.as<uint32_t>()[r],
                               ref_u.data(), ref_sc, ref_su);
        }
    }

    // 7. Adversarial Witness: Non-standard geometry early-return guard across all 4 fused kernels.
    //    Must exit cleanly without touching outputs or diverging barriers.
    {
        GuardedBuf dummy_in(size_t(2 * I) * sizeof(float), false);
        GuardedBuf h_keep(size_t(N) * sizeof(float), false);
        GuardedBuf out_poison(size_t(N) * sizeof(float), false);
        GuardedBuf xu_poison(size_t(I >> 2) * sizeof(uint32_t), false);
        GuardedBuf sc_poison(sizeof(float), false);
        GuardedBuf su_poison(sizeof(uint32_t), false);
        std::memset(h_keep.ptr, 0x33, size_t(N) * sizeof(float));
        std::memset(out_poison.ptr, 0x5A, size_t(N) * sizeof(float));
        std::memset(xu_poison.ptr, 0x5A, size_t(I >> 2) * sizeof(uint32_t));
        std::memset(sc_poison.ptr, 0x5A, sizeof(float));
        std::memset(su_poison.ptr, 0x5A, sizeof(uint32_t));

        rt.run(dim_rms_norm_quant(0), [&]() {
            call_rms_norm_quant(0, dummy_in.as<float>(), dummy_in.as<float>(), out_poison.as<float>(),
                                xu_poison.as<uint32_t>(), sc_poison.as<float>(), su_poison.as<uint32_t>(),
                                1024, EPS, 1);
        }, 256, 1);
        rt.run(dim_conv_prepare_quant(0), [&]() {
            call_conv_prepare_quant(dummy_in.as<float>(), dummy_in.as<float>(), DYN_STRIDE,
                                    dummy_in.as<float>(), out_poison.as<float>(),
                                    xu_poison.as<uint32_t>(), sc_poison.as<float>(), su_poison.as<uint32_t>(),
                                    N, 32, 1);
        }, 256, 2);
        rt.run(dim_conv_res_rms_quant(0), [&]() {
            call_conv_res_rms_quant(dummy_in.as<float>(), dummy_in.as<float>(), DYN_STRIDE,
                                    dummy_in.as<float>(), h_keep.as<float>(), dummy_in.as<float>(),
                                    out_poison.as<float>(), xu_poison.as<uint32_t>(), sc_poison.as<float>(),
                                    su_poison.as<uint32_t>(), N, 32, EPS, 1);
        }, 256, 3);
        rt.run(dim_swiglu_quant(0), [&]() {
            call_swiglu_quant(dummy_in.as<float>(), out_poison.as<float>(),
                              xu_poison.as<uint32_t>(), sc_poison.as<float>(), su_poison.as<uint32_t>(),
                              3072, 1);
        }, 256, 1);

        const uint8_t* hk = static_cast<const uint8_t*>(h_keep.ptr);
        const uint8_t* op = static_cast<const uint8_t*>(out_poison.ptr);
        const uint8_t* xp = static_cast<const uint8_t*>(xu_poison.ptr);
        for (size_t i = 0; i < size_t(N) * sizeof(float); ++i) {
            if (hk[i] != 0x33u || op[i] != 0x5Au) {
                std::fprintf(stderr, "FAIL early-return guard mutated h/out at byte %zu\n", i);
                return 1;
            }
        }
        if (xp[0] != 0x5Au || *sc_poison.as<uint32_t>() != 0x5A5A5A5Au || *su_poison.as<uint32_t>() != 0x5A5A5A5Au) {
            std::fprintf(stderr, "FAIL early-return guard mutated quant outputs\n");
            return 1;
        }
    }

    std::printf("FIBER_ORACLE_OK\n");
    return 0;
}
'''


def _instrument_kernel_smem_poison(ksrc: str) -> str:
    _, var_names = parse_shared_decls(ksrc)
    if not var_names:
        return ksrc
    last_end = -1
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", ksrc[pos:])
        if not m:
            break
        cur = pos + m.end()
        tail = ksrc[cur:]
        skip = re.match(r"\s*(?:(?:alignas|__align__)\s*\([^)]*\)\s*|volatile\s*)*", tail)
        c2 = cur + (skip.end() if skip else 0)
        m_agg = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", ksrc[c2:])
        if m_agg:
            lb = c2 + m_agg.end() - 1
            rb = find_matching(ksrc, lb, "{", "}")
            semi = ksrc.find(";", rb + 1)
        else:
            semi = ksrc.find(";", c2)
        if semi < 0:
            break
        last_end = semi + 1
        pos = semi + 1
    if last_end < 0:
        return ksrc
    poison_stmts = " ".join(f"std::memset(&{v}, 0xA5, sizeof({v}));" for v in var_names)
    inject = f"\n    if (CtaRuntime::g_cta->claim_smem_poison()) {{ {poison_stmts} }}\n"
    return ksrc[:last_end] + inject + ksrc[last_end:]


def run_r3_fiber_oracle(hip_src: str, tag: str = "x39_fiber") -> List[Tuple[str, str]]:
    clean = strip_comments(hip_src)
    helpers = extract_all_device_helpers(clean)
    ksrcs: Dict[str, str] = {}
    poisoned: List[str] = []
    for fk in FUSED_KERNELS:
        ksrc = extract_function(clean, fk)
        if ksrc is None:
            return [("R3_KERNEL_MISSING", f"cannot extract {fk} from musa_fast_dflash2.hip")]
        ksrcs[fk] = ksrc
        poisoned.append(_instrument_kernel_smem_poison(ksrc))
    try:
        adapters = _build_kernel_adapters(ksrcs)
    except ValueError as ex:
        return [("R3_SIGNATURE_ADAPTER_ERR", str(ex))]
    cpp = (
        FIBER_PRELUDE
        + "\n// --- Extracted __device__ helpers ---\n"
        + "\n\n".join(helpers)
        + "\n\n// --- Extracted fused kernels (0xA5 SMEM-poisoned) ---\n"
        + "\n\n".join(poisoned)
        + "\n\n"
        + adapters
        + "\n"
        + FIBER_TEST_MAIN
    )
    exe = compile_cached_cpp(cpp, tag, include_dirs=(MUSA_COMPAT_INC,))
    res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or "FIBER_ORACLE_OK" not in res.stdout:
        return [(
            "R3_FIBER_ORACLE_FAILED",
            f"rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )]
    return []


# =============================================================================
# Section 5: R4 Instrumented Mock CUDA Runtime for Real MusaFastDflash2 Source
# =============================================================================

MOCK_CUDA_RUNTIME_H = r'''
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidValue = 11,
    cudaErrorNotReady = 600,
};
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
};
static constexpr unsigned cudaStreamDefault = 0u;
static constexpr unsigned cudaStreamNonBlocking = 1u;
static constexpr unsigned cudaEventDefault = 0u;
static constexpr unsigned cudaEventDisableTiming = 2u;
static constexpr unsigned cudaHostAllocDefault = 0u;

struct MockStreamObj { int id; int dev; bool destroyed; };
using cudaStream_t = MockStreamObj*;
struct MockEventObj  { int id; int dev; bool destroyed; cudaStream_t last_rec_stream; };
using cudaEvent_t = MockEventObj*;

struct MockAllocRec {
    void* ptr = nullptr;
    size_t size = 0;
    int dev = 0;
    bool is_host = false;
    bool alive = true;
    int free_count = 0;
};

struct MockTraceEv {
    std::string op;
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    const void* dst = nullptr;
    const void* src = nullptr;
    size_t size = 0;
    int kind = -1;
};

struct MockCudaState {
    int cur_dev = 0;
    int next_stream_id = 1;
    int next_event_id = 1;
    cudaError_t last_err = cudaSuccess;

    std::unordered_map<void*, MockAllocRec> dev_allocs;
    std::unordered_map<void*, MockAllocRec> host_allocs;
    std::vector<MockStreamObj*> streams;
    std::vector<MockEventObj*> events_pool;

    size_t period_dev_malloc_bytes = 0;
    size_t period_dev_malloc_count = 0;
    size_t total_imma_pack_calls = 0;
    size_t period_imma_quant_calls = 0;
    size_t period_fused_triple_matches = 0;
    std::map<std::string, int> period_kernel_counts;
    std::vector<MockTraceEv> trace;

    // Pointer-level zero-copy & slot-isolation tracking.
    std::set<const void*> period_shared_weight_ptrs;
    std::set<const void*> period_slot_mutable_ptrs;
    bool has_pending_fused_triple = false;
    std::tuple<const void*, const void*, const void*> pending_fused_triple{nullptr, nullptr, nullptr};

    // Fault injectors for error-rollback & cleanup testing (disabled when <= 0 / false).
    int fail_malloc_countdown = 0;
    bool fail_event_record_once = false;
    bool fail_event_sync_once = false;

    int double_free_errors = 0;
    int unknown_free_errors = 0;
    int uaf_errors = 0;
    std::vector<std::string> violations;

    void reset_period() {
        period_dev_malloc_bytes = 0;
        period_dev_malloc_count = 0;
        period_imma_quant_calls = 0;
        period_fused_triple_matches = 0;
        period_kernel_counts.clear();
        period_shared_weight_ptrs.clear();
        period_slot_mutable_ptrs.clear();
        has_pending_fused_triple = false;
        pending_fused_triple = {nullptr, nullptr, nullptr};
        trace.clear();
    }

    void note_shared_ptr(const void* p) {
        if (p) period_shared_weight_ptrs.insert(p);
    }
    void note_slot_ptr(const void* p) {
        if (p) period_slot_mutable_ptrs.insert(p);
    }
    void note_fused_triple(const void* u32, const void* sc, const void* su, const char* where) {
        if (!u32 || !sc || !su ||
            (reinterpret_cast<uintptr_t>(u32) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(sc) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(su) & 15u) != 0u) {
            record_violation(std::string("MISALIGNED_OR_NULL_FUSED_TRIPLE at ") + where);
        }
        has_pending_fused_triple = true;
        pending_fused_triple = {u32, sc, su};
    }
    void consume_prequant_triple(const void* u32, const void* sc, const void* su, const char* where) {
        if (!has_pending_fused_triple) return;
        if (std::make_tuple(u32, sc, su) != pending_fused_triple) {
            record_violation(std::string("FUSED_TRIPLE_MISMATCH at ") + where);
        } else {
            ++period_fused_triple_matches;
        }
        has_pending_fused_triple = false;
    }

    void record_violation(const std::string& msg) { violations.push_back(msg); }

    bool is_live_dev_ptr(const void* p) const {
        if (!p) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        for (const auto& kv : dev_allocs) {
            if (!kv.second.alive) continue;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(kv.first);
            const uintptr_t hi = lo + kv.second.size;
            if (addr >= lo && addr < hi) return true;
        }
        return false;
    }

    bool is_known_freed_dev_ptr(const void* p) const {
        if (!p) return false;
        if (is_live_dev_ptr(p)) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        for (const auto& kv : dev_allocs) {
            if (kv.second.alive) continue;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(kv.first);
            const uintptr_t hi = lo + kv.second.size;
            if (addr >= lo && addr < hi) return true;
        }
        return false;
    }

    bool is_live_host_ptr(const void* p) const {
        if (!p) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        for (const auto& kv : host_allocs) {
            if (!kv.second.alive) continue;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(kv.first);
            const uintptr_t hi = lo + kv.second.size;
            if (addr >= lo && addr < hi) return true;
        }
        return false;
    }

    void check_ptr_not_uaf(const void* p, const char* where) {
        if (is_known_freed_dev_ptr(p)) {
            ++uaf_errors;
            record_violation(std::string("USE_AFTER_FREE at ") + where);
        }
    }

    size_t live_dev_alloc_count() const {
        size_t c = 0;
        for (const auto& kv : dev_allocs) if (kv.second.alive) ++c;
        return c;
    }
    size_t live_dev_alloc_bytes() const {
        size_t s = 0;
        for (const auto& kv : dev_allocs) if (kv.second.alive) s += kv.second.size;
        return s;
    }
    size_t live_host_alloc_count() const {
        size_t c = 0;
        for (const auto& kv : host_allocs) if (kv.second.alive) ++c;
        return c;
    }
    size_t live_stream_count() const {
        size_t c = 0;
        for (const auto* s : streams) if (!s->destroyed) ++c;
        return c;
    }
    size_t live_event_count() const {
        size_t c = 0;
        for (const auto* e : events_pool) if (!e->destroyed) ++c;
        return c;
    }
};

inline MockCudaState& mock_cuda() {
    static MockCudaState st;
    return st;
}

inline const char* cudaGetErrorString(cudaError_t e) {
    return (e == cudaSuccess) ? "no error" : "mock cuda error";
}
inline cudaError_t cudaGetLastError() {
    auto e = mock_cuda().last_err;
    mock_cuda().last_err = cudaSuccess;
    return e;
}
inline cudaError_t cudaGetDevice(int* dev) {
    if (!dev) return cudaErrorInvalidValue;
    *dev = mock_cuda().cur_dev;
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int dev) {
    if (dev < 0) return cudaErrorInvalidValue;
    mock_cuda().cur_dev = dev;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() {
    mock_cuda().trace.push_back({"cudaDeviceSynchronize", nullptr, nullptr, nullptr, nullptr, 0, -1});
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    if (st.fail_malloc_countdown > 0) {
        if (--st.fail_malloc_countdown == 0) {
            *p = nullptr;
            st.last_err = cudaErrorMemoryAllocation;
            return cudaErrorMemoryAllocation;
        }
    }
    const size_t alloc_sz = std::max<size_t>(bytes, 16u);
    void* mem = std::calloc(1u, alloc_sz);
    if (!mem) return cudaErrorMemoryAllocation;
    *p = mem;
    st.dev_allocs[mem] = MockAllocRec{mem, bytes, st.cur_dev, false, true, 0};
    st.period_dev_malloc_bytes += bytes;
    st.period_dev_malloc_count += 1;
    st.trace.push_back({"cudaMalloc", nullptr, nullptr, mem, nullptr, bytes, -1});
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto& st = mock_cuda();
    auto it = st.dev_allocs.find(p);
    if (it == st.dev_allocs.end()) {
        ++st.unknown_free_errors;
        st.record_violation("cudaFree on unknown pointer");
        return cudaErrorInvalidValue;
    }
    if (!it->second.alive) {
        ++st.double_free_errors;
        st.record_violation("DOUBLE_FREE in cudaFree");
        return cudaErrorInvalidValue;
    }
    it->second.alive = false;
    it->second.free_count += 1;
    st.trace.push_back({"cudaFree", nullptr, nullptr, p, nullptr, it->second.size, -1});
    // Quarantine freed address (poisoned, never reused within this short-lived test process)
    // so both false-positive address-reuse and false-negative UAF are eliminated.
    if (it->second.size > 0) std::memset(p, 0xDD, std::min<size_t>(it->second.size, 4096u));
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    const size_t alloc_sz = std::max<size_t>(bytes, 16u);
    void* mem = std::calloc(1u, alloc_sz);
    if (!mem) return cudaErrorMemoryAllocation;
    *p = mem;
    auto& st = mock_cuda();
    st.host_allocs[mem] = MockAllocRec{mem, bytes, st.cur_dev, true, true, 0};
    st.trace.push_back({"cudaMallocHost", nullptr, nullptr, mem, nullptr, bytes, -1});
    return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned) { return cudaMallocHost(p, bytes); }
inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    auto& st = mock_cuda();
    auto it = st.host_allocs.find(p);
    if (it == st.host_allocs.end()) {
        ++st.unknown_free_errors;
        st.record_violation("cudaFreeHost on unknown pointer");
        return cudaErrorInvalidValue;
    }
    if (!it->second.alive) {
        ++st.double_free_errors;
        st.record_violation("DOUBLE_FREE in cudaFreeHost");
        return cudaErrorInvalidValue;
    }
    it->second.alive = false;
    it->second.free_count += 1;
    st.trace.push_back({"cudaFreeHost", nullptr, nullptr, p, nullptr, it->second.size, -1});
    if (it->second.size > 0) std::memset(p, 0xCC, std::min<size_t>(it->second.size, 4096u));
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    auto& st = mock_cuda();
    if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) st.check_ptr_not_uaf(dst, "cudaMemcpy.dst");
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) st.check_ptr_not_uaf(src, "cudaMemcpy.src");
    if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
    st.trace.push_back({"cudaMemcpy", nullptr, nullptr, dst, src, bytes, int(kind)});
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
    auto& st = mock_cuda();
    if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) st.check_ptr_not_uaf(dst, "cudaMemcpyAsync.dst");
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) st.check_ptr_not_uaf(src, "cudaMemcpyAsync.src");
    if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
    st.trace.push_back({"cudaMemcpyAsync", s, nullptr, dst, src, bytes, int(kind)});
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* dst, int v, size_t bytes) {
    mock_cuda().check_ptr_not_uaf(dst, "cudaMemset");
    if (bytes > 0 && dst) std::memset(dst, v, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* dst, int v, size_t bytes, cudaStream_t s) {
    mock_cuda().check_ptr_not_uaf(dst, "cudaMemsetAsync");
    if (bytes > 0 && dst) std::memset(dst, v, bytes);
    mock_cuda().trace.push_back({"cudaMemsetAsync", s, nullptr, dst, nullptr, bytes, -1});
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
    auto& st = mock_cuda();
    auto* obj = new MockStreamObj{st.next_stream_id++, st.cur_dev, false};
    st.streams.push_back(obj);
    *s = obj;
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, 0u); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaSuccess;
    if (s->destroyed) {
        mock_cuda().record_violation("DOUBLE_DESTROY cudaStreamDestroy");
        return cudaErrorInvalidValue;
    }
    s->destroyed = true;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    mock_cuda().trace.push_back({"cudaStreamSynchronize", s, nullptr, nullptr, nullptr, 0, -1});
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
    auto& st = mock_cuda();
    auto* obj = new MockEventObj{st.next_event_id++, st.cur_dev, false, nullptr};
    st.events_pool.push_back(obj);
    *e = obj;
    return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e, 0u); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (!e) return cudaSuccess;
    if (e->destroyed) {
        mock_cuda().record_violation("DOUBLE_DESTROY cudaEventDestroy");
        return cudaErrorInvalidValue;
    }
    e->destroyed = true;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    if (!e || e->destroyed) {
        mock_cuda().record_violation("cudaEventRecord on null/destroyed event");
        return cudaErrorInvalidValue;
    }
    if (mock_cuda().fail_event_record_once) {
        mock_cuda().fail_event_record_once = false;
        mock_cuda().last_err = cudaErrorInvalidValue;
        return cudaErrorInvalidValue;
    }
    e->last_rec_stream = s;
    mock_cuda().trace.push_back({"cudaEventRecord", s, e, nullptr, nullptr, 0, -1});
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (!e || e->destroyed) {
        mock_cuda().record_violation("cudaStreamWaitEvent on null/destroyed event");
        return cudaErrorInvalidValue;
    }
    mock_cuda().trace.push_back({"cudaStreamWaitEvent", s, e, nullptr, nullptr, 0, -1});
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (!e || e->destroyed) {
        mock_cuda().record_violation("cudaEventSynchronize on null/destroyed event");
        return cudaErrorInvalidValue;
    }
    if (mock_cuda().fail_event_sync_once) {
        mock_cuda().fail_event_sync_once = false;
        mock_cuda().last_err = cudaErrorInvalidValue;
        return cudaErrorInvalidValue;
    }
    mock_cuda().trace.push_back({"cudaEventSynchronize", e->last_rec_stream, e, nullptr, nullptr, 0, -1});
    return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    if (!e || e->destroyed) return cudaErrorInvalidValue;
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
    if (ms) *ms = 0.01f;
    return cudaSuccess;
}

inline cudaStream_t herd_mock_extract_stream(dim3, dim3) { return nullptr; }
inline cudaStream_t herd_mock_extract_stream(dim3, dim3, size_t) { return nullptr; }
inline cudaStream_t herd_mock_extract_stream(dim3, dim3, size_t, cudaStream_t s) { return s; }

template <class T>
inline void herd_mock_check_arg(const T& val, const char* kname) {
    if constexpr (std::is_pointer_v<std::decay_t<T>>) {
        mock_cuda().check_ptr_not_uaf(reinterpret_cast<const void*>(val), kname);
    }
}

template <class T>
inline const void* herd_mock_as_ptr(const T& val) {
    if constexpr (std::is_pointer_v<std::decay_t<T>>) {
        return reinterpret_cast<const void*>(val);
    }
    return nullptr;
}

template <class... Args>
inline void herd_mock_launch_kernel(const char* name, cudaStream_t st, Args&&... args) {
    auto& mc = mock_cuda();
    mc.period_kernel_counts[name] += 1;
    mc.trace.push_back({std::string("kernel:") + name, st, nullptr, nullptr, nullptr, 0, -1});
    (herd_mock_check_arg(args, name), ...);

    auto tup = std::forward_as_tuple(args...);
    if constexpr (sizeof...(Args) >= 5) {
        if (std::strcmp(name, "fast_df2_fill_embed_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<2>(tup)));
        }
    }
    if constexpr (sizeof...(Args) >= 4) {
        if (std::strcmp(name, "fast_df2_rope_table_kernel") == 0) {
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<2>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<3>(tup)));
        }
    }
    if constexpr (sizeof...(Args) >= 8) {
        if (std::strcmp(name, "fast_df2_rms_norm_quant_u8_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<2>(tup)));
            const void* u32 = herd_mock_as_ptr(std::get<3>(tup));
            const void* sc = herd_mock_as_ptr(std::get<4>(tup));
            const void* su = herd_mock_as_ptr(std::get<5>(tup));
            mc.note_slot_ptr(u32); mc.note_slot_ptr(sc); mc.note_slot_ptr(su);
            mc.note_fused_triple(u32, sc, su, name);
        }
    }
    if constexpr (sizeof...(Args) >= 9) {
        if (std::strcmp(name, "fast_df2_conv_prepare_quant_u8_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<3>(tup)));
            const void* u32 = herd_mock_as_ptr(std::get<4>(tup));
            const void* sc = herd_mock_as_ptr(std::get<5>(tup));
            const void* su = herd_mock_as_ptr(std::get<6>(tup));
            mc.note_slot_ptr(u32); mc.note_slot_ptr(sc); mc.note_slot_ptr(su);
            mc.note_fused_triple(u32, sc, su, name);
        }
    }
    if constexpr (sizeof...(Args) >= 13) {
        if (std::strcmp(name, "fast_df2_conv_res_rms_quant_u8_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<3>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<4>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<5>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<6>(tup)));
            const void* u32 = herd_mock_as_ptr(std::get<7>(tup));
            const void* sc = herd_mock_as_ptr(std::get<8>(tup));
            const void* su = herd_mock_as_ptr(std::get<9>(tup));
            mc.note_slot_ptr(u32); mc.note_slot_ptr(sc); mc.note_slot_ptr(su);
            mc.note_fused_triple(u32, sc, su, name);
        }
    }
    if constexpr (sizeof...(Args) >= 6) {
        if (std::strcmp(name, "fast_df2_swiglu_quant_u8_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            const void* u32 = herd_mock_as_ptr(std::get<1>(tup));
            const void* sc = herd_mock_as_ptr(std::get<2>(tup));
            const void* su = herd_mock_as_ptr(std::get<3>(tup));
            mc.note_slot_ptr(u32); mc.note_slot_ptr(sc); mc.note_slot_ptr(su);
            mc.note_fused_triple(u32, sc, su, name);
        }
    }
    if constexpr (sizeof...(Args) >= 7) {
        if (std::strcmp(name, "fast_df2_gqa_attn_0spill_kernel") == 0 ||
            std::strcmp(name, "fast_df2_gqa_attn_splitk_part_kernel") == 0) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<2>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<3>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<4>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<5>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<6>(tup)));
        }
    }
    if (std::strcmp(name, "fast_df2_select_kernel") == 0) {
        if constexpr (sizeof...(Args) >= 13) {
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<0>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<1>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<2>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<3>(tup)));
            mc.note_shared_ptr(herd_mock_as_ptr(std::get<4>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<11>(tup)));
            mc.note_slot_ptr(herd_mock_as_ptr(std::get<12>(tup)));
            if constexpr (std::is_integral_v<std::decay_t<decltype(std::get<6>(tup))>> &&
                          std::is_integral_v<std::decay_t<decltype(std::get<10>(tup))>> &&
                          std::is_same_v<std::decay_t<decltype(std::get<11>(tup))>, int32_t*> &&
                          std::is_same_v<std::decay_t<decltype(std::get<12>(tup))>, float*>) {
                const int nd = int(std::get<6>(tup));
                const int32_t anchor = int32_t(std::get<10>(tup));
                int32_t* out_tok = std::get<11>(tup);
                float* out_prob = std::get<12>(tup);
                if (out_tok && out_prob) {
                    for (int i = 0; i < nd && i < 16; ++i) {
                        out_tok[i] = anchor * 100 + i + 1;
                        out_prob[i] = 0.125f * float(i + 1) + 0.001f * float(anchor & 63);
                    }
                }
            }
        }
    }
}
'''

MOCK_CUDA_FP16_H = r'''
#pragma once
#include <cstdint>
struct __half { uint16_t bits; };
'''

MOCK_NATIVE_MMVQ_HPP = r'''
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
inline std::size_t native_q8_1_bytes(int n_in, int ncols = 1) {
    if (n_in <= 0 || (n_in % 32) != 0 || ncols <= 0) return 0;
    return std::size_t(ncols) * std::size_t(n_in / 32) * 36u;
}
inline bool native_mmvq_supported(int t) { return t == 8 || t == 12 || t == 14; }
inline void native_quantize_q8_1(const float*, void*, int, int, void*) {}
inline void native_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
}
'''

MOCK_IMMA_STUBS_CPP = r'''
namespace herd::grouped_moe {

void imma_pack_u8_rows(const float*, uint8_t* dst, int, int, int, int) {
    mock_cuda().total_imma_pack_calls += 1;
    if (dst) dst[0] = 0x42u;
}
void imma_pack_u4_rows(const float*, uint8_t* dst, int, int, int, int) {
    mock_cuda().total_imma_pack_calls += 1;
    if (dst) dst[0] = 0x24u;
}
const ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) noexcept { return nullptr; }

bool imma_quant_compact_u8(const float* x, const void*, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out,
                           const uint16_t*) {
    auto& mc = mock_cuda();
    mc.check_ptr_not_uaf(x, "imma_quant_compact_u8.x");
    mc.check_ptr_not_uaf(scratch, "imma_quant_compact_u8.scratch");
    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (!x || !scratch || !out || need == 0 || need > scratch_bytes) return false;
    const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(scratch);
    out->x_u32 = reinterpret_cast<const uint32_t*>(base);
    out->x_scales = reinterpret_cast<const float*>(base + codes_b);
    out->x_sums = reinterpret_cast<const uint32_t*>(base + codes_b + scales_b);
    out->n_in = n_in;
    out->rows = rows;
    mc.period_imma_quant_calls += 1;
    if (mc.has_pending_fused_triple) {
        mc.record_violation("REDUNDANT_IMMA_QUANT_OVERWRITING_UNCONSUMED_FUSED_TRIPLE");
    }
    mc.trace.push_back({"imma_quant_compact_u8", static_cast<cudaStream_t>(stream), nullptr, scratch, x, size_t(n_in), rows});
    return true;
}

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float) {
    auto& mc = mock_cuda();
    mc.check_ptr_not_uaf(w.base, "imma_u8_decode_prequant.w");
    mc.check_ptr_not_uaf(cx.x_u32, "imma_u8_decode_prequant.x_u32");
    mc.check_ptr_not_uaf(cx.x_scales, "imma_u8_decode_prequant.x_scales");
    mc.check_ptr_not_uaf(cx.x_sums, "imma_u8_decode_prequant.x_sums");
    mc.check_ptr_not_uaf(y, "imma_u8_decode_prequant.y");
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || cx.n_in != w.n_in) return false;
    mc.note_shared_ptr(w.base);
    mc.note_slot_ptr(cx.x_u32); mc.note_slot_ptr(cx.x_scales); mc.note_slot_ptr(cx.x_sums); mc.note_slot_ptr(y);
    mc.consume_prequant_triple(cx.x_u32, cx.x_scales, cx.x_sums, "imma_u8_decode_prequant");
    mc.trace.push_back({"imma_u8_decode_prequant", static_cast<cudaStream_t>(stream), nullptr, y, w.base, size_t(w.n_out), cx.rows});
    return true;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float) {
    auto& mc = mock_cuda();
    mc.check_ptr_not_uaf(w.base, "imma_u4_dense_decode_prequant.w");
    mc.check_ptr_not_uaf(cx.x_u32, "imma_u4_dense_decode_prequant.x_u32");
    mc.check_ptr_not_uaf(cx.x_scales, "imma_u4_dense_decode_prequant.x_scales");
    mc.check_ptr_not_uaf(cx.x_sums, "imma_u4_dense_decode_prequant.x_sums");
    mc.check_ptr_not_uaf(y, "imma_u4_dense_decode_prequant.y");
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || cx.n_in != w.n_in) return false;
    mc.note_shared_ptr(w.base);
    mc.note_slot_ptr(cx.x_u32); mc.note_slot_ptr(cx.x_scales); mc.note_slot_ptr(cx.x_sums); mc.note_slot_ptr(y);
    mc.consume_prequant_triple(cx.x_u32, cx.x_scales, cx.x_sums, "imma_u4_dense_decode_prequant");
    mc.trace.push_back({"imma_u4_dense_decode_prequant", static_cast<cudaStream_t>(stream), nullptr, y, w.base, size_t(w.n_out), cx.rows});
    return true;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void*, size_t, const void*, float) {
    auto& mc = mock_cuda();
    mc.check_ptr_not_uaf(w.base, "imma_u4_dense_decode.w");
    mc.check_ptr_not_uaf(x, "imma_u4_dense_decode.x");
    mc.check_ptr_not_uaf(y, "imma_u4_dense_decode.y");
    mc.trace.push_back({"imma_u4_dense_decode", static_cast<cudaStream_t>(stream), nullptr, y, w.base, size_t(w.n_out), rows});
    return true;
}

} // namespace herd::grouped_moe
'''


def _preprocess_hip_for_mock_host(hip_src: str) -> str:
    src = strip_comments(hip_src)
    out_parts: List[str] = []
    pos = 0
    pat_dev = re.compile(
        r"(?:^|\n)[ \t]*(?:template\s*<[^>]*>\s*)?(?:static\s+)?(?:__global__|__device__|__forceinline__\s+__device__)\b"
    )
    while True:
        m = pat_dev.search(src, pos)
        if not m:
            out_parts.append(src[pos:])
            break
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        lb = src.find("{", m.end())
        if lb < 0:
            out_parts.append(src[pos:])
            break
        hdr = src[ls:lb]
        if "__host__" in hdr or ";" in hdr:
            out_parts.append(src[pos : m.end()])
            pos = m.end()
            continue
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            out_parts.append(src[pos:])
            break
        out_parts.append(src[pos:ls])
        out_parts.append("\n")
        pos = rb + 1
    src = "".join(out_parts)

    rewritten: List[str] = []
    pos = 0
    launch_pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*<<<")
    while True:
        m = launch_pat.search(src, pos)
        if not m:
            rewritten.append(src[pos:])
            break
        kname = m.group(1)
        cfg_start = m.end()
        cfg_end = src.find(">>>", cfg_start)
        if cfg_end < 0:
            rewritten.append(src[pos:])
            break
        cfg_text = src[cfg_start:cfg_end].strip()
        lp = src.find("(", cfg_end + 3)
        if lp < 0:
            rewritten.append(src[pos:])
            break
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            rewritten.append(src[pos:])
            break
        args_text = src[lp + 1 : rp].strip()
        rewritten.append(src[pos : m.start()])
        if args_text:
            rewritten.append(
                f'herd_mock_launch_kernel("{kname}", herd_mock_extract_stream({cfg_text}), {args_text})'
            )
        else:
            rewritten.append(
                f'herd_mock_launch_kernel("{kname}", herd_mock_extract_stream({cfg_text}))'
            )
        pos = rp + 1
    return "".join(rewritten)


def build_tiny_safetensors_dir(
    out_dir: pathlib.Path,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    vocab_size: int = 64,
) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    N = hidden_size
    I = intermediate_size
    L = num_layers
    HD = 128
    HQ = num_heads * HD
    KV = num_kv_heads * HD
    G = 16
    DYN_R = 2 * 2 * (N // G)
    TAP_LAYERS = [0] if L == 1 else [0, 8, 16, 24, 32]
    TAP_N = len(TAP_LAYERS) * N

    cfg = {
        "hidden_size": N,
        "num_hidden_layers": L,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": HD,
        "intermediate_size": I,
        "vocab_size": vocab_size,
        "block_size": 8,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "is_causal": True,
        "use_gemma_norm": False,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 0,
            "conv_kernel_size": 2,
            "conv_group_size": G,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 0.0,
            "target_layer_ids": TAP_LAYERS,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: List[Tuple[str, str, List[int]]] = [
        ("fc.weight", "BF16", [N, TAP_N]),
        ("hidden_norm.weight", "BF16", [N]),
        ("norm.weight", "BF16", [N]),
        ("candidate_selector.hidden_projection.weight", "BF16", [256, N]),
        ("candidate_selector.predecessor_codebook", "BF16", [vocab_size, 256]),
        ("candidate_selector.successor_codebook", "BF16", [vocab_size, 256]),
    ]
    for l in range(L):
        p = f"layers.{l}."
        tensors.extend([
            (p + "input_layernorm.weight", "BF16", [N]),
            (p + "post_attention_layernorm.weight", "BF16", [N]),
            (p + "self_attn.q_norm.weight", "BF16", [HD]),
            (p + "self_attn.k_norm.weight", "BF16", [HD]),
            (p + "attention_conv.base_kernel", "BF16", [4, N]),
            (p + "mlp_conv.base_kernel", "BF16", [4, N]),
            (p + "attention_conv.kernel_projection.weight", "BF16", [DYN_R, N]),
            (p + "mlp_conv.kernel_projection.weight", "BF16", [DYN_R, N]),
            (p + "self_attn.q_proj.weight", "BF16", [HQ, N]),
            (p + "self_attn.k_proj.weight", "BF16", [KV, N]),
            (p + "self_attn.v_proj.weight", "BF16", [KV, N]),
            (p + "self_attn.o_proj.weight", "BF16", [N, HQ]),
            (p + "mlp.gate_proj.weight", "BF16", [I, N]),
            (p + "mlp.up_proj.weight", "BF16", [I, N]),
            (p + "mlp.down_proj.weight", "BF16", [N, I]),
        ])

    header: Dict[str, object] = {}
    max_bytes = 0
    for name, dtype, shape in tensors:
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * 2
        if nbytes > max_bytes:
            max_bytes = nbytes
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [0, nbytes]}

    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(out_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        chunk = b"\x80\x3f" * (1 << 16)
        rem = max_bytes
        while rem > 0:
            take = min(rem, len(chunk))
            f.write(chunk[:take])
            rem -= take
    return out_dir


R4_RUNTIME_HARNESS_CPP = r'''
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "R4_FAIL: %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

static int trace_count(const std::vector<MockTraceEv>& tr, const std::string& op) {
    int c = 0;
    for (const auto& e : tr) if (e.op == op) ++c;
    return c;
}

static int kcount(const char* name) {
    auto it = mock_cuda().period_kernel_counts.find(name);
    return it == mock_cuda().period_kernel_counts.end() ? 0 : it->second;
}

int main(int argc, char** argv) {
    using herd::grouped_moe::MusaFastDflash2;
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <mode> <dir_2048_5l> <dir_512_1l>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string dir_full = argv[2];
    const std::string dir_small = argv[3];

    void* fake_head = nullptr;
    void* fake_taps = nullptr;
    CHECK(cudaMalloc(&fake_head, 64u * 2048u * sizeof(float)) == cudaSuccess, "alloc fake_head");
    CHECK(cudaMalloc(&fake_taps, 8u * 5u * 2048u * sizeof(float)) == cudaSuccess, "alloc fake_taps");
    cudaStream_t ext_stream = nullptr;
    CHECK(cudaStreamCreate(&ext_stream) == cudaSuccess, "create ext_stream");

    int embed_cb_calls = 0;
    auto make_embed_cb = [&](int dim) {
        return [&embed_cb_calls, dim](int32_t tok, float* out) {
            ++embed_cb_calls;
            for (int i = 0; i < dim; ++i) out[i] = float((tok + i) & 15) * 0.1f;
        };
    };

    if (mode == "full_suite" || mode == "u4_fused_suite") {
        std::string err;

        // ---- Row 1: Invalid clone matrix + overwrite-clone clean release ----
        if (mode == "full_suite") {
            MusaFastDflash2 empty_m, target;
            err.clear();
            CHECK(!target.clone_shared_weights_from(empty_m, err) && !err.empty(),
                  "clone from unloaded master must fail");
            err.clear();
            CHECK(!empty_m.clone_shared_weights_from(empty_m, err) && !err.empty(),
                  "self-clone (empty) must fail");

            MusaFastDflash2 partial;
            CHECK(partial.load(dir_small, 0, err), "load partial small");
            err.clear();
            CHECK(!partial.clone_shared_weights_from(partial, err) && !err.empty(),
                  "self-clone (loaded) must fail");
            err.clear();
            CHECK(!target.clone_shared_weights_from(partial, err) && !err.empty(),
                  "clone before bind_host_embed/bind_head must fail");
            CHECK(partial.bind_host_embed(make_embed_cb(512), err), "bind embed partial");
            err.clear();
            CHECK(!target.clone_shared_weights_from(partial, err) && !err.empty(),
                  "clone before bind_head must fail");

            // Overwrite-clone onto an already loaded target must cleanly free target's old resources.
            CHECK(partial.bind_head(fake_head, 0u, 64, 1.0f, err), "bind head partial");
            CHECK(target.load(dir_small, 0, err), "pre-load target before overwrite-clone");
            CHECK(target.clone_shared_weights_from(partial, err), "overwrite-clone onto loaded target");
            target.release();
            partial.release();
            CHECK(mock_cuda().live_dev_alloc_count() == 2u && mock_cuda().live_host_alloc_count() == 0u &&
                  mock_cuda().live_event_count() == 0u && mock_cuda().live_stream_count() == 1u,
                  "Row 1 leak after partial/target release");
        }

        // ---- Row 2..7: Master + Zero-Copy Clone + Fused Dispatch + Async Ordering + Dual-Slot + Out-of-Order Destroy ----
        {
            auto master = std::make_unique<MusaFastDflash2>();
            auto clone = std::make_unique<MusaFastDflash2>();

            mock_cuda().reset_period();
            mock_cuda().total_imma_pack_calls = 0;
            CHECK(master->load(dir_full, 0, err), ("master load failed: " + err).c_str());
            CHECK(master->bind_host_embed(make_embed_cb(2048), err), ("master bind_embed: " + err).c_str());
            CHECK(master->bind_head(fake_head, 0u, 64, 1.0f, err), ("master bind_head: " + err).c_str());
            const size_t master_malloc_bytes = mock_cuda().period_dev_malloc_bytes;
            const size_t packs_after_master = mock_cuda().total_imma_pack_calls;
            CHECK(master->vram_bytes() > 0 && packs_after_master > 0, "master loaded weights");

            mock_cuda().reset_period();
            CHECK(clone->clone_shared_weights_from(*master, err), ("clone failed: " + err).c_str());
            const size_t clone_malloc_bytes = mock_cuda().period_dev_malloc_bytes;
            CHECK(mock_cuda().total_imma_pack_calls == packs_after_master,
                  "clone must NOT re-pack any weights");
            CHECK(clone->loaded(), "clone must report loaded()==true");
            CHECK(clone->stream() != nullptr && clone->stream() != master->stream(),
                  "clone must own a distinct CUDA stream");
            CHECK(clone->vram_bytes() > 0 && clone->vram_bytes() == clone_malloc_bytes,
                  "clone vram_bytes() must equal per-slot allocations (no shared weight double-count)");
            CHECK(clone_malloc_bytes * 3u < master_malloc_bytes,
                  "clone allocated too much VRAM (suspected weight copy instead of SharedWeights)");

            // Invalid draft_launch args must fail-closed WITHOUT poisoning inflight state!
            err.clear();
            CHECK(!master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 10, 0, nullptr, err) && !err.empty(),
                  "ndraft=0 must fail-closed");
            err.clear();
            CHECK(!master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 10, 8, nullptr, err) && !err.empty(),
                  "ndraft=8 (>7) must fail-closed");
            err.clear();
            CHECK(!master->draft_launch(nullptr, 2, 0, 10, 3, nullptr, err) && !err.empty(),
                  "n_new>0 with null taps must fail-closed");

            // Fused quant dispatch count check (HERD_MUSA_FAST_DF2_FUSE_QUANT=1, L=5, N=2048, I=6144)
            mock_cuda().reset_period();
            CHECK(master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 101, 4, ext_stream, err),
                  ("master draft_launch failed: " + err).c_str());
            CHECK(kcount("fast_df2_rms_norm_quant_u8_kernel") == 1, "expected 1x rms_norm_quant");
            CHECK(kcount("fast_df2_conv_prepare_quant_u8_kernel") == 10, "expected 10x conv_prepare_quant");
            CHECK(kcount("fast_df2_conv_res_rms_quant_u8_kernel") == 9, "expected 9x conv_res_rms_quant");
            CHECK(kcount("fast_df2_swiglu_quant_u8_kernel") == 5, "expected 5x swiglu_quant");
            CHECK(kcount("fast_df2_conv_res_rms_kernel") == 1, "l=L-1 must preserve fast_df2_conv_res_rms_kernel for im.fn");
            CHECK(kcount("fast_df2_rms_norm_kernel") == 0, "l=0 rms_norm must be fused");
            CHECK(kcount("fast_df2_conv_prepare_kernel") == 0, "conv_prepare must be fused");
            CHECK(kcount("fast_df2_swiglu_fused_kernel") == 0, "swiglu must be fused");
            CHECK(mock_cuda().period_imma_quant_calls == 6u,
                  "5L n_new=0 fused must call imma_quant_compact_u8 exactly 6x (5 ao + 1 mask_rows)");

            // Strict async event ordering + zero StreamSync/EventSync + pointer-level zero-copy & slot isolation
            {
                const auto& tr = mock_cuda().trace;
                const cudaStream_t m_st = static_cast<cudaStream_t>(master->stream());
                CHECK(mock_cuda().period_fused_triple_matches == 25u,
                      "5L fused draft_launch must pass all 25 fused (x_u32, x_scales, x_sums) triples to IMMA prequant");
                CHECK(trace_count(tr, "cudaStreamSynchronize") == 0, "draft_launch called cudaStreamSynchronize");
                CHECK(trace_count(tr, "cudaEventSynchronize") == 0, "draft_launch called cudaEventSynchronize");
                CHECK(trace_count(tr, "cudaDeviceSynchronize") == 0, "draft_launch called cudaDeviceSynchronize");

                // Snapshot master's shared-weight pointers and per-slot mutable pointers.
                const auto master_shared_ptrs = mock_cuda().period_shared_weight_ptrs;
                const auto master_slot_ptrs = mock_cuda().period_slot_mutable_ptrs;
                CHECK(master_shared_ptrs.size() >= 25u, "expected >=25 distinct shared weight pointers captured");
                CHECK(master_slot_ptrs.size() >= 20u, "expected >=20 distinct per-slot mutable pointers captured");

                int idx_rec_wait = -1, idx_wait_ev = -1, idx_first_k = -1, idx_last_k = -1, idx_last_d2h = -1, idx_rec_done = -1;
                cudaEvent_t ev_wait = nullptr, ev_done = nullptr;
                for (int i = 0; i < int(tr.size()); ++i) {
                    const auto& e = tr[size_t(i)];
                    if (e.op == "cudaEventRecord" && e.stream == ext_stream && idx_rec_wait < 0) {
                        idx_rec_wait = i; ev_wait = e.event;
                    }
                    if (e.op == "cudaStreamWaitEvent" && e.stream == m_st && e.event == ev_wait && idx_wait_ev < 0) {
                        idx_wait_ev = i;
                    }
                    if (e.op.rfind("kernel:", 0) == 0 && e.stream == m_st) {
                        if (idx_first_k < 0) idx_first_k = i;
                        idx_last_k = i;
                    }
                    if (e.op == "cudaMemcpyAsync" && e.kind == int(cudaMemcpyDeviceToHost) && e.stream == m_st) {
                        CHECK(mock_cuda().is_live_host_ptr(e.dst),
                              "draft_launch D2H MemcpyAsync dst must be pinned host memory");
                        idx_last_d2h = i;
                    }
                    if (e.op == "cudaEventRecord" && e.stream == m_st) {
                        idx_rec_done = i; ev_done = e.event;
                    }
                }
                CHECK(idx_rec_wait >= 0 && idx_wait_ev > idx_rec_wait,
                      "draft_launch must record ev_wait on wait_stream then cudaStreamWaitEvent on slot stream");
                CHECK(idx_first_k > idx_wait_ev, "slot kernels must launch AFTER cudaStreamWaitEvent");
                CHECK(idx_last_d2h > idx_last_k, "D2H cudaMemcpyAsync must happen AFTER select kernel");
                CHECK(idx_rec_done > idx_last_d2h && ev_done != nullptr,
                      "cudaEventRecord(ev_done) must be AFTER D2H cudaMemcpyAsync");

                // Inflight mutual-exclusion 6-hit gauntlet: ALL 6 invalid ops while master inflight
                // must fail-closed with non-empty err WITHOUT corrupting master's inflight state!
                int32_t bad_d[7]; float bad_p[7];
                err.clear();
                CHECK(!master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 999, 2, nullptr, err) && !err.empty(),
                      "reentrant draft_launch while inflight must fail-closed");
                err.clear();
                CHECK(!master->draft(static_cast<const float*>(fake_taps), 0, 0, 999, 2, bad_d, bad_p, nullptr, err) && !err.empty(),
                      "sync draft() while inflight must fail-closed");
                err.clear();
                CHECK(!master->context(static_cast<const float*>(fake_taps), 1, 0, nullptr, err) && !err.empty(),
                      "context() while inflight must fail-closed");
                err.clear();
                CHECK(!master->bind_host_embed(make_embed_cb(2048), err) && !err.empty(),
                      "bind_host_embed() while inflight must fail-closed");
                err.clear();
                CHECK(!master->bind_head(fake_head, 0u, 64, 1.0f, err) && !err.empty(),
                      "bind_head() while inflight must fail-closed");
                err.clear();
                CHECK(!master->draft_finish(3, bad_d, bad_p, err) && !err.empty(),
                      "draft_finish with mismatched ndraft must fail-closed");

                // Cloning FROM an inflight master must SUCCEED (SharedWeights is immutable) without disturbing master!
                {
                    MusaFastDflash2 inflight_peer;
                    CHECK(inflight_peer.clone_shared_weights_from(*master, err),
                          ("clone from inflight master failed: " + err).c_str());
                    inflight_peer.release();
                }

                // Dual-slot interleaved: launch clone while master inflight; verify pointer-level zero-copy & isolation!
                mock_cuda().reset_period();
                CHECK(clone->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 202, 5, nullptr, err),
                      ("clone interleaved launch failed: " + err).c_str());
                CHECK(mock_cuda().period_fused_triple_matches == 25u,
                      "clone 5L fused draft_launch must pass all 25 fused triples to IMMA prequant");
                CHECK(trace_count(mock_cuda().trace, "cudaStreamWaitEvent") == 0,
                      "wait_stream=nullptr should not invoke cudaStreamWaitEvent");
                CHECK(trace_count(mock_cuda().trace, "cudaStreamSynchronize") == 0,
                      "clone draft_launch must not StreamSync");

                // Pointer-level proof: shared weight pointer sets are 100% identical, slot mutable sets are 100% disjoint!
                CHECK(mock_cuda().period_shared_weight_ptrs == master_shared_ptrs,
                      "clone shared weight device pointers differ from master (suspected weight copy!)");
                for (const void* sp : mock_cuda().period_slot_mutable_ptrs) {
                    if (master_slot_ptrs.count(sp) != 0u) {
                        std::fprintf(stderr, "R4_FAIL: slot mutable pointer %p aliased between master and clone!\n", sp);
                        return 1;
                    }
                }

                int32_t cd[7]; float cp[7];
                for (int i = 0; i < 7; ++i) { cd[i] = 0x7777; cp[i] = -99.0f; }
                mock_cuda().reset_period();
                CHECK(clone->draft_finish(5, cd, cp, err), ("clone finish failed: " + err).c_str());
                CHECK(trace_count(mock_cuda().trace, "cudaEventSynchronize") >= 1,
                      "draft_finish must call cudaEventSynchronize");
                for (int i = 0; i < 5; ++i) {
                    CHECK(cd[i] == 202 * 100 + i + 1, "clone draft token corrupted/aliased");
                    CHECK(std::fabs(cp[i] - (0.125f * float(i + 1) + 0.001f * float(202 & 63))) < 1e-6f,
                          "clone draft prob corrupted/aliased");
                }
                for (int i = 5; i < 7; ++i) CHECK(cd[i] == 0 && cp[i] == 0.0f, "clone tail not zeroed");

                // Now finish master: original anchor=101, nd=4 must survive all 6 invalid ops + inflight clone + clone run!
                int32_t md[7]; float mp[7];
                for (int i = 0; i < 7; ++i) { md[i] = 0x5555; mp[i] = -55.0f; }
                mock_cuda().reset_period();
                CHECK(master->draft_finish(4, md, mp, err), ("master finish failed: " + err).c_str());
                bool synced_ev_done = false;
                for (const auto& e : mock_cuda().trace) {
                    if (e.op == "cudaEventSynchronize" && e.event == ev_done) synced_ev_done = true;
                }
                CHECK(synced_ev_done, "master draft_finish must synchronize its recorded ev_done");
                for (int i = 0; i < 4; ++i) {
                    CHECK(md[i] == 101 * 100 + i + 1, "master draft token corrupted");
                    CHECK(std::fabs(mp[i] - (0.125f * float(i + 1) + 0.001f * float(101 & 63))) < 1e-6f,
                          "master draft prob corrupted");
                }
                for (int i = 4; i < 7; ++i) CHECK(md[i] == 0 && mp[i] == 0.0f, "master tail not zeroed");

                err.clear();
                CHECK(!master->draft_finish(4, md, mp, err) && !err.empty(),
                      "double draft_finish without launch must fail-closed");
            }

            // wait_stream == slot.stream() + nullable drafts/probs pointers
            {
                mock_cuda().reset_period();
                CHECK(clone->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 303, 2, clone->stream(), err),
                      "same-stream wait launch failed");
                CHECK(trace_count(mock_cuda().trace, "cudaStreamWaitEvent") == 0,
                      "wait_stream == slot.stream() should not issue redundant cudaStreamWaitEvent");
                int32_t d[7];
                CHECK(clone->draft_finish(2, d, nullptr, err), "draft_finish with probs=nullptr failed");
                CHECK(d[0] == 30301 && d[1] == 30302 && d[2] == 0, "same-stream result mismatch");
            }

            // Inflight reset() must synchronize ev_done and clear inflight cleanly
            {
                CHECK(master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 404, 3, nullptr, err),
                      "launch before reset");
                mock_cuda().reset_period();
                master->reset();
                CHECK(trace_count(mock_cuda().trace, "cudaEventSynchronize") >= 1,
                      "reset() while inflight must synchronize ev_done");
                int32_t d[7]; float p[7];
                err.clear();
                CHECK(!master->draft_finish(3, d, p, err), "draft_finish after inflight reset must fail");
                CHECK(master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 405, 3, nullptr, err),
                      "launch after inflight reset must succeed");
                CHECK(master->draft_finish(3, d, p, err), "finish after post-reset launch");
                CHECK(d[0] == 40501, "post-reset output mismatch");
            }

            // Out-of-order destroy + chained clone (master -> clone -> clone2; destroy master -> clone -> clone2)!
            {
                const size_t live_before_master_del = mock_cuda().live_dev_alloc_bytes();
                CHECK(master->draft_launch(static_cast<const float*>(fake_taps), 0, 0, 505, 2, nullptr, err),
                      "launch master before destroy");
                mock_cuda().reset_period();
                master.reset();
                CHECK(trace_count(mock_cuda().trace, "cudaEventSynchronize") >= 1,
                      "master destructor while inflight must synchronize ev_done");
                const size_t live_after_master_del = mock_cuda().live_dev_alloc_bytes();
                CHECK(live_after_master_del >= 80u * 1024u * 1024u,
                      "destroying master freed shared weights prematurely while clone still alive!");
                CHECK(live_after_master_del < live_before_master_del,
                      "destroying master did not free master's per-slot buffers");

                // Chain-clone clone2 FROM clone AFTER original master is already destroyed!
                auto clone2 = std::make_unique<MusaFastDflash2>();
                mock_cuda().reset_period();
                CHECK(clone2->clone_shared_weights_from(*clone, err),
                      ("chained clone from surviving clone failed: " + err).c_str());
                CHECK(clone2->vram_bytes() == mock_cuda().period_dev_malloc_bytes,
                      "chained clone2 vram_bytes() must equal per-slot allocations only");

                const int cb_before = embed_cb_calls;
                CHECK(clone->draft_launch(static_cast<const float*>(fake_taps), 2, 0, 606, 6, ext_stream, err),
                      ("clone draft_launch (n_new=2) AFTER master destroyed failed: " + err).c_str());
                int32_t cd[7]; float cp[7];
                CHECK(clone->draft_finish(6, cd, cp, err),
                      ("clone draft_finish AFTER master destroyed failed: " + err).c_str());
                CHECK(embed_cb_calls > cb_before, "shared host_embed_fn broken after master destroyed");
                CHECK(cd[0] == 60601 && cd[5] == 60606 && cd[6] == 0, "clone post-master-destroy tokens mismatch");

                // Destroy clone1; clone2 must STILL survive and run both async + sync draft() with 0 UAF!
                clone.reset();
                CHECK(clone2->draft_launch(static_cast<const float*>(fake_taps), 1, 0, 701, 4, ext_stream, err),
                      ("clone2 async draft_launch after master & clone1 destroyed failed: " + err).c_str());
                CHECK(clone2->draft_finish(4, cd, cp, err) && cd[0] == 70101 && cd[3] == 70104 && cd[4] == 0,
                      "clone2 async draft_finish tokens mismatch");
                CHECK(clone2->draft(static_cast<const float*>(fake_taps), 0, 2, 707, 3, cd, cp, nullptr, err),
                      ("sync draft() on clone2 failed: " + err).c_str());
                CHECK(cd[0] == 70701 && cd[2] == 70703 && cd[3] == 0, "sync draft() tokens mismatch");

                clone2.reset();
            }

            if (mock_cuda().uaf_errors != 0) {
                for (const auto& v : mock_cuda().violations) {
                    std::fprintf(stderr, "  VIOLATION: %s\n", v.c_str());
                }
            }
            CHECK(mock_cuda().uaf_errors == 0, "USE_AFTER_FREE detected");
            CHECK(mock_cuda().double_free_errors == 0, "DOUBLE_FREE detected");
            CHECK(mock_cuda().unknown_free_errors == 0, "UNKNOWN_FREE detected");
            CHECK(mock_cuda().violations.empty(),
                  ("Mock CUDA violation: " + mock_cuda().violations.front()).c_str());
            CHECK(mock_cuda().live_dev_alloc_count() == 2u, "device memory leak after master+clone+clone2 destroyed");
            CHECK(mock_cuda().live_host_alloc_count() == 0u, "pinned host memory leak after master+clone+clone2 destroyed");
            CHECK(mock_cuda().live_stream_count() == 1u, "stream leak after master+clone+clone2 destroyed");
            CHECK(mock_cuda().live_event_count() == 0u, "event leak after master+clone+clone2 destroyed");
        }

        // ---- Non-(2048, 6144, 16) geometry fallback ----
        if (mode == "full_suite") {
            std::string err2;
            MusaFastDflash2 small_m;
            CHECK(small_m.load(dir_small, 0, err2), ("load small failed: " + err2).c_str());
            CHECK(small_m.bind_host_embed(make_embed_cb(512), err2), "bind small embed");
            CHECK(small_m.bind_head(fake_head, 0u, 64, 1.0f, err2), "bind small head");
            mock_cuda().reset_period();
            int32_t d[7]; float p[7];
            CHECK(small_m.draft(static_cast<const float*>(fake_taps), 0, 0, 11, 2, d, p, nullptr, err2),
                  ("small draft failed: " + err2).c_str());
            CHECK(kcount("fast_df2_rms_norm_quant_u8_kernel") == 0 &&
                  kcount("fast_df2_conv_prepare_quant_u8_kernel") == 0 &&
                  kcount("fast_df2_conv_res_rms_quant_u8_kernel") == 0 &&
                  kcount("fast_df2_swiglu_quant_u8_kernel") == 0,
                  "non-(2048,6144,16) geometry MUST fall back to original unfused kernels");
            CHECK(kcount("fast_df2_rms_norm_kernel") == 1 &&
                  kcount("fast_df2_conv_prepare_kernel") == 2 &&
                  kcount("fast_df2_conv_res_rms_kernel") == 2 &&
                  kcount("fast_df2_swiglu_fused_kernel") == 1,
                  "non-(2048,6144,16) fallback must invoke original 4 kernels");
            small_m.release();
        }
    } else if (mode == "error_rollback_suite") {
        // Dedicated failure-injection + rollback + sticky CUDA error hygiene suite.
        std::string err;
        MusaFastDflash2 master, clone;
        CHECK(master.load(dir_full, 0, err), ("err_rb master load: " + err).c_str());
        CHECK(master.bind_host_embed(make_embed_cb(2048), err), "err_rb bind_embed");
        CHECK(master.bind_head(fake_head, 0u, 64, 1.0f, err), "err_rb bind_head");
        CHECK(clone.clone_shared_weights_from(master, err), "err_rb clone");

        // 1) Overwrite-clone onto an INFLIGHT target must synchronize target's ev_done before releasing!
        {
            MusaFastDflash2 busy_target;
            CHECK(busy_target.clone_shared_weights_from(master, err), "init busy_target");
            CHECK(busy_target.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 311, 2, nullptr, err),
                  "launch busy_target");
            mock_cuda().reset_period();
            CHECK(busy_target.clone_shared_weights_from(master, err), "overwrite-clone onto inflight target");
            CHECK(trace_count(mock_cuda().trace, "cudaEventSynchronize") >= 1,
                  "overwrite-clone onto inflight target must synchronize ev_done before release");
            busy_target.release();
        }

        // 2) Partial-failure OOM rollback during clone_shared_weights_from() -> 0 leaks, master untouched!
        {
            const size_t dev_b = mock_cuda().live_dev_alloc_count();
            const size_t host_b = mock_cuda().live_host_alloc_count();
            const size_t st_b = mock_cuda().live_stream_count();
            const size_t ev_b = mock_cuda().live_event_count();
            MusaFastDflash2 oom_clone;
            mock_cuda().fail_malloc_countdown = 5;
            err.clear();
            CHECK(!oom_clone.clone_shared_weights_from(master, err) && !err.empty(),
                  "OOM during clone_shared_weights_from must fail-closed");
            mock_cuda().fail_malloc_countdown = 0;
            CHECK(!oom_clone.loaded() && oom_clone.vram_bytes() == 0u,
                  "failed clone must leave loaded()==false and vram_bytes()==0");
            CHECK(mock_cuda().live_dev_alloc_count() == dev_b &&
                  mock_cuda().live_host_alloc_count() == host_b &&
                  mock_cuda().live_stream_count() == st_b &&
                  mock_cuda().live_event_count() == ev_b,
                  "OOM rollback in clone_shared_weights_from leaked GPU/host/stream/event resources!");
        }

        // 3) host_embed_fn exception inside draft_launch -> clean fail, RAII restores async_enqueue_only!
        {
            std::string err3;
            MusaFastDflash2 ex_m;
            bool should_throw = false;
            CHECK(ex_m.load(dir_small, 0, err3), "load small for exception rollback");
            CHECK(ex_m.bind_host_embed([&](int32_t tok, float* out) {
                if (should_throw) throw std::runtime_error("injected_embed_boom");
                for (int i = 0; i < 512; ++i) out[i] = float((tok + i) & 7) * 0.1f;
            }, err3), "bind throwing embed");
            CHECK(ex_m.bind_head(fake_head, 0u, 64, 1.0f, err3), "bind small head for ex_m");
            should_throw = true;
            err3.clear();
            CHECK(!ex_m.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 88, 2, nullptr, err3) && !err3.empty(),
                  "throwing embed callback inside draft_launch must fail-closed");
            int32_t d[7]; float p[7];
            err3.clear();
            CHECK(!ex_m.draft_finish(2, d, p, err3), "exception inside draft_launch must not leave slot inflight");
            should_throw = false;
            mock_cuda().reset_period();
            CHECK(ex_m.draft(static_cast<const float*>(fake_taps), 0, 0, 89, 2, d, p, nullptr, err3),
                  ("sync draft() after failed draft_launch failed: " + err3).c_str());
            CHECK(trace_count(mock_cuda().trace, "cudaStreamSynchronize") >= 1,
                  "async_enqueue_only flag leaked true after draft_launch exception!");
            CHECK(d[0] == 8901 && d[1] == 8902 && d[2] == 0, "post-exception sync draft mismatch");
            ex_m.release();
        }

        // 4) cudaEventRecord failure in draft_launch(wait_stream) -> clean fail, sticky error cleared, retry succeeds!
        {
            mock_cuda().fail_event_record_once = true;
            err.clear();
            CHECK(!clone.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 312, 2, ext_stream, err) && !err.empty(),
                  "cudaEventRecord failure in draft_launch must fail-closed");
            int32_t d[7]; float p[7];
            err.clear();
            CHECK(!clone.draft_finish(2, d, p, err), "failed draft_launch must NOT mark slot inflight");
            CHECK(clone.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 312, 2, ext_stream, err),
                  ("retry draft_launch after cudaEventRecord failure failed: " + err).c_str());
            CHECK(clone.draft_finish(2, d, p, err) && d[0] == 31201, "retry draft_finish failed");
        }

        // 5) cudaEventSynchronize failure in draft_finish -> must clear draft_inflight AND consume sticky
        //    cudaGetLastError() so neither this slot nor a healthy peer slot is poisoned on next launch!
        {
            CHECK(clone.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 313, 2, nullptr, err),
                  "launch before ev_sync fail");
            mock_cuda().fail_event_sync_once = true;
            int32_t d[7]; float p[7];
            err.clear();
            CHECK(!clone.draft_finish(2, d, p, err) && !err.empty(),
                  "cudaEventSynchronize failure in draft_finish must fail-closed");
            // Healthy peer slot (master) on same thread must NOT be poisoned by unconsumed sticky error!
            err.clear();
            CHECK(master.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 315, 2, nullptr, err),
                  ("peer slot draft_launch poisoned after sibling draft_finish event sync error (missing cudaGetLastError clear): " + err).c_str());
            CHECK(master.draft_finish(2, d, p, err) && d[0] == 31501, "peer recovery finish failed");
            // Same slot (clone) must also recover cleanly!
            err.clear();
            CHECK(clone.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 314, 2, nullptr, err),
                  ("recovery draft_launch after draft_finish sync failure failed: " + err).c_str());
            CHECK(clone.draft_finish(2, d, p, err) && d[0] == 31401, "recovery finish failed");
        }

        clone.release();
        master.release();
        CHECK(mock_cuda().live_dev_alloc_count() == 2u && mock_cuda().live_host_alloc_count() == 0u &&
              mock_cuda().live_stream_count() == 1u && mock_cuda().live_event_count() == 0u,
              "error_rollback_suite leaked resources after cleanup");
    } else if (mode == "prof_async_suite") {
        // HERD_MUSA_FAST_DF2_PROF=1 x Async draft_launch/draft_finish interaction:
        // must not leak profiler events or synchronize inside draft_launch!
        std::string err;
        MusaFastDflash2 m;
        CHECK(m.load(dir_full, 0, err), ("prof_async load failed: " + err).c_str());
        CHECK(m.bind_host_embed(make_embed_cb(2048), err), "prof_async bind_embed");
        CHECK(m.bind_head(fake_head, 0u, 64, 1.0f, err), "prof_async bind_head");
        const size_t ev_before = mock_cuda().live_event_count();
        mock_cuda().reset_period();
        CHECK(m.draft_launch(static_cast<const float*>(fake_taps), 0, 0, 91, 3, ext_stream, err),
              ("prof_async draft_launch failed: " + err).c_str());
        CHECK(trace_count(mock_cuda().trace, "cudaStreamSynchronize") == 0,
              "PROF=1 must not cause cudaStreamSynchronize inside draft_launch");
        CHECK(mock_cuda().live_event_count() == ev_before,
              "PROF=1 leaked temporary profiler events during draft_launch");
        int32_t d[7]; float p[7];
        CHECK(m.draft_finish(3, d, p, err) && d[0] == 9101 && d[2] == 9103 && d[3] == 0,
              "prof_async draft_finish failed");
        // Sync draft() under PROF=1 must also succeed cleanly with 0 event leaks.
        CHECK(m.draft(static_cast<const float*>(fake_taps), 0, 0, 92, 3, d, p, nullptr, err),
              "prof_async sync draft failed");
        CHECK(mock_cuda().live_event_count() == ev_before, "PROF=1 leaked profiler events in sync draft()");
        m.release();
        CHECK(mock_cuda().live_event_count() == 0u, "events leaked after prof_async release");
    } else if (mode == "fuse_off_fallback") {
        std::string err;
        MusaFastDflash2 m;
        CHECK(m.load(dir_full, 0, err), ("fuse_off load failed: " + err).c_str());
        CHECK(m.bind_host_embed(make_embed_cb(2048), err), "fuse_off bind_embed");
        CHECK(m.bind_head(fake_head, 0u, 64, 1.0f, err), "fuse_off bind_head");
        mock_cuda().reset_period();
        int32_t d[7]; float p[7];
        CHECK(m.draft(static_cast<const float*>(fake_taps), 0, 0, 77, 4, d, p, nullptr, err),
              ("fuse_off draft failed: " + err).c_str());
        CHECK(kcount("fast_df2_rms_norm_quant_u8_kernel") == 0 &&
              kcount("fast_df2_conv_prepare_quant_u8_kernel") == 0 &&
              kcount("fast_df2_conv_res_rms_quant_u8_kernel") == 0 &&
              kcount("fast_df2_swiglu_quant_u8_kernel") == 0,
              "HERD_MUSA_FAST_DF2_FUSE_QUANT=0 must dispatch 0 fused kernels");
        CHECK(kcount("fast_df2_rms_norm_kernel") == 1 &&
              kcount("fast_df2_conv_prepare_kernel") == 10 &&
              kcount("fast_df2_conv_res_rms_kernel") == 10 &&
              kcount("fast_df2_swiglu_fused_kernel") == 5,
              "HERD_MUSA_FAST_DF2_FUSE_QUANT=0 must dispatch original 4 kernels");
        CHECK(mock_cuda().period_imma_quant_calls == 31u,
              "HERD_MUSA_FAST_DF2_FUSE_QUANT=0 n_new=0 5L must invoke imma_quant_compact_u8 31x");
        m.release();
    } else {
        std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }

    cudaStreamDestroy(ext_stream);
    cudaFree(fake_taps);
    cudaFree(fake_head);
    std::printf("R4_RUNTIME_OK:%s\n", mode.c_str());
    return 0;
}
'''


def _ensure_mock_fixture_dirs() -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    inc_dir = BUILD_CACHE / "mock_inc"
    (inc_dir / "strata" / "kernels").mkdir(parents=True, exist_ok=True)
    (inc_dir / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")
    (inc_dir / "cuda_fp16.h").write_text(MOCK_CUDA_FP16_H, encoding="utf-8")
    (inc_dir / "strata" / "kernels" / "native_mmvq.hpp").write_text(MOCK_NATIVE_MMVQ_HPP, encoding="utf-8")

    dir_full = BUILD_CACHE / "fixture_2048_6144_5l"
    if not (dir_full / "model.safetensors").exists() or not (dir_full / "config.json").exists():
        build_tiny_safetensors_dir(
            dir_full, hidden_size=2048, intermediate_size=6144, num_layers=5, num_heads=16, num_kv_heads=2
        )
    dir_small = BUILD_CACHE / "fixture_512_512_1l"
    if not (dir_small / "model.safetensors").exists() or not (dir_small / "config.json").exists():
        build_tiny_safetensors_dir(
            dir_small, hidden_size=512, intermediate_size=512, num_layers=1, num_heads=4, num_kv_heads=1
        )
    return inc_dir, dir_full, dir_small


# Table-driven R4 runtime execution scenarios: (mode, env_overrides)
R4_SCENARIO_TABLE: Tuple[Tuple[str, Dict[str, str]], ...] = (
    ("full_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),
    ("u4_fused_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "1", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),
    ("prof_async_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "1"}),
    ("fuse_off_fallback", {ENV_NAME: "0", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),
    ("error_rollback_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),
)


def run_r4_mock_runtime(
    hpp_src: str,
    hip_src: str,
    tag: str = "x39_r4",
    scenarios: Sequence[Tuple[str, Dict[str, str]]] = R4_SCENARIO_TABLE,
) -> List[Tuple[str, str]]:
    inc_dir, dir_full, dir_small = _ensure_mock_fixture_dirs()
    h_digest = hashlib.sha256((hpp_src + hip_src).encode("utf-8")).hexdigest()[:12]
    priv_inc = BUILD_CACHE / f"priv_{tag}_{h_digest}"
    priv_inc.mkdir(parents=True, exist_ok=True)
    (priv_inc / "musa_fast_dflash2.hpp").write_text(hpp_src, encoding="utf-8")

    mocked_hip = _preprocess_hip_for_mock_host(hip_src)
    wrapper_cpp = (
        "#define __MUSA_BUILD__ 1\n"
        "#define __device__\n"
        "#define __host__\n"
        "#define __forceinline__ inline\n"
        "#include <cuda_runtime.h>\n"
        "#include <cuda_fp16.h>\n"
        '#include "imma_repack.hpp"\n'
        '#include "imma_u4_experts.hpp"\n'
        + MOCK_IMMA_STUBS_CPP
        + "\n// --- Preprocessed musa_fast_dflash2.hip (host logic verbatim) ---\n"
        + mocked_hip
        + "\n// --- R4 Behavioral Harness ---\n"
        + R4_RUNTIME_HARNESS_CPP
    )
    exe = compile_cached_cpp(
        wrapper_cpp,
        tag,
        include_dirs=(priv_inc, inc_dir, GM_SRC, MUSA_COMPAT_INC),
    )

    errs: List[Tuple[str, str]] = []
    for mode, overrides in scenarios:
        env = dict(os.environ)
        for k in ISOLATED_DF2_ENV_KEYS:
            env.pop(k, None)
        env.update(overrides)
        res = subprocess.run([str(exe), mode, str(dir_full), str(dir_small)],
                             capture_output=True, text=True, env=env, timeout=60)
        if res.returncode != 0 or f"R4_RUNTIME_OK:{mode}" not in res.stdout:
            errs.append((
                f"R4_{mode.upper()}_FAILED",
                f"rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            ))
    return errs


# =============================================================================
# Section 6: R5 Single-Fault Adversarial Mutants (17 Mutants, 100% Kill Gate)
# =============================================================================

def _replace_in_function(src: str, fn_name: str, old_pat: str, repl: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, fn_name)
    if fn is None:
        raise RuntimeError(f"mutant anchor function {fn_name} not found")
    mutated_fn, n = re.subn(old_pat, repl, fn, count=1)
    if n != 1:
        raise RuntimeError(f"mutant pattern {old_pat!r} did not match in {fn_name}")
    idx = clean.find(fn)
    assert idx >= 0
    return clean[:idx] + mutated_fn + clean[idx + len(fn) :]


def _inject_at_fn_body_start(src: str, fn_name: str, snippet: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, fn_name)
    if fn is None:
        raise RuntimeError(f"mutant anchor function {fn_name} not found")
    lb = fn.find("{")
    assert lb >= 0
    mutated_fn = fn[: lb + 1] + "\n    " + snippet + "\n" + fn[lb + 1 :]
    idx = clean.find(fn)
    return clean[:idx] + mutated_fn + clean[idx + len(fn) :]


def _drop_first_syncthreads(src: str, fn_name: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, fn_name)
    if fn and re.search(r"__syncthreads\s*\(\s*\)\s*;", fn):
        return _replace_in_function(clean, fn_name, r"__syncthreads\s*\(\s*\)\s*;", "/* MUTANT_NO_SYNC */")
    # Barrier may live inside a __device__ reduction helper called by fn_name (e.g. fast_df2_block_sum_f_256).
    for helper_name in ("fast_df2_block_sum_f_256", "fast_df2_block_max_f_256", "fast_df2_block_sum_u_256"):
        hsrc = extract_function(clean, helper_name)
        if hsrc and re.search(r"__syncthreads\s*\(\s*\)\s*;", hsrc):
            return _replace_in_function(clean, helper_name, r"__syncthreads\s*\(\s*\)\s*;", "/* MUTANT_NO_SYNC */")
    raise RuntimeError(f"no __syncthreads() found in {fn_name} or reduction helpers")


def _corrupt_clone_alias_slot_xn(src: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, "clone_shared_weights_from")
    if fn is None:
        raise RuntimeError("clone_shared_weights_from not found")
    # Alias clone's mutable xn pointer to master's xn pointer (while keeping owned_dev intact -> no double-free,
    # pure slot-aliasing hazard caught by pointer-level isolation audit).
    return _replace_in_function(
        clean, "clone_shared_weights_from",
        r"\bim\.loaded\s*=\s*true\s*;",
        "im.xn = mim.xn; im.loaded = true;",
    )


def _corrupt_rms_nz_use_totss(src: str) -> str:
    return _replace_in_function(
        src, "fast_df2_rms_norm_quant_u8_kernel",
        r"row_amax\s*>\s*0\.0f",
        "tot_ss > 0.0f",
    )


def _corrupt_zero_row_xsums(src: str) -> str:
    clean = strip_comments(src)
    for fn in ("fast_df2_rms_norm_quant_u8_kernel", "fast_df2_pack4_u8"):
        fsrc = extract_function(clean, fn)
        if not fsrc:
            continue
        for pat, repl in (
            (r"(\w*sums\w*\s*\[\s*\w+\s*\]\s*=)[^;]+;", r"\1 0u;"),
            (r"\b512u\b", "0u"),
            (r"2048u\s*\*\s*128u", "0u"),
        ):
            if re.search(pat, fsrc):
                return _replace_in_function(clean, fn, pat, repl)
    raise RuntimeError("cannot inject zero-row x_sums fault")


def _corrupt_conv_b0_guard(src: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, "fast_df2_conv_prepare_quant_u8_kernel")
    if fn is None:
        raise RuntimeError("fast_df2_conv_prepare_quant_u8_kernel not found")
    for pat, repl in (
        (r"\bb\s*>\s*0\b", "true"),
        (r"\bb\s*>=\s*1\b", "true"),
        (r"b\s*-\s*o\s*<\s*0", "false"),
        (r"b\s*-\s*1\s*>=\s*0", "true"),
    ):
        if re.search(pat, fn):
            return _replace_in_function(clean, "fast_df2_conv_prepare_quant_u8_kernel", pat, repl)
    raise RuntimeError("no b==0 guard pattern found in fast_df2_conv_prepare_quant_u8_kernel")


def _corrupt_swiglu_sign(src: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, "fast_df2_swiglu_quant_u8_kernel")
    if fn is None:
        raise RuntimeError("fast_df2_swiglu_quant_u8_kernel not found")
    for pat, repl in (
        (r"sigmoidf_fast\s*\(\s*([^)]+)\s*\)", r"sigmoidf_fast(-(\1))"),
        (r"fast_df2_sigmoidf\s*\(\s*([^)]+)\s*\)", r"fast_df2_sigmoidf(-(\1))"),
        (r"\*\s*u\.x\b", "* (-u.x)"),
        (r"-\s*g\b", "+g"),
        (r"\*\s*u\b", "* (-u)"),
    ):
        if re.search(pat, fn):
            return _replace_in_function(clean, "fast_df2_swiglu_quant_u8_kernel", pat, repl)
    raise RuntimeError("no swiglu sign target found")


def _corrupt_master_early_free_shared(src: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, "release")
    if fn is None:
        raise RuntimeError("release() not found")
    # Locate the shared_ptr<SharedWeights> member & its owned device pointer vector.
    sw_m = re.search(r"\bstruct\s+SharedWeights\s*\{", clean)
    vec_name = "owned_dev"
    if sw_m:
        rb = find_matching(clean, sw_m.end() - 1, "{", "}")
        sw_body = clean[sw_m.end() : rb]
        vm = re.search(r"std::vector\s*<\s*void\s*\*\s*>\s*(\w+)\s*;", sw_body)
        if vm:
            vec_name = vm.group(1)
    # Match `<obj>.<shared_mem>.reset();` or `<shared_mem>.reset();` inside release().
    rm = re.search(r"((?:\w+\s*(?:\.|->)\s*)?\w*shared\w*)\.reset\s*\(\s*\)\s*;", fn)
    if not rm:
        raise RuntimeError("cannot find shared_ptr reset() inside release()")
    sh_expr = rm.group(1)
    inject = (
        f"if ({sh_expr} && !{sh_expr}->{vec_name}.empty() && {sh_expr}->{vec_name}[0]) "
        f"{{ (void)cudaFree({sh_expr}->{vec_name}[0]); }} "
    )
    return _replace_in_function(clean, "release", re.escape(rm.group(0)), inject + rm.group(0))


def _corrupt_non_musa_else_stub(hpp: str) -> str:
    idx = hpp.find("#else")
    if idx < 0:
        raise RuntimeError("#else not found in musa_fast_dflash2.hpp")
    head, tail = hpp[:idx], hpp[idx:]
    tail_mut, n = re.subn(r"\bdraft_launch\b", "draft_launch_removed", tail, count=1)
    if n != 1:
        raise RuntimeError("draft_launch not found in #else branch")
    return head + tail_mut


# =============================================================================
# Section 7: UnitTest Suite
# =============================================================================

class TestWaveX39FastDf2FuseShared(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = FAST_HPP.read_text(encoding="utf-8")
        cls.hip = FAST_HIP.read_text(encoding="utf-8")

    def test_r1_static_sfu_and_isolation(self) -> None:
        errs = audit_r1_static(self.hpp, self.hip)
        self.assertEqual(errs, [], "R1 static/SFU/isolation failures:\n" +
                         "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r2_env_failclosed_cct(self) -> None:
        errs = run_r2_env_cct(self.hip, tag="x39_r2_env")
        self.assertEqual(errs, [], f"R2 {ENV_NAME} 10-point fail-closed CCT failures:\n" +
                         "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r3_fused_kernels_256fiber_0ulp_oracle(self) -> None:
        errs = run_r3_fiber_oracle(self.hip, tag="x39_r3_fiber")
        self.assertEqual(errs, [], "R3 256-fiber 0-ULP + SMEM-poison + mprotect failures:\n" +
                         "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r4_shared_weights_and_async_runtime(self) -> None:
        errs = run_r4_mock_runtime(self.hpp, self.hip, tag="x39_r4_runtime")
        self.assertEqual(errs, [], "R4 SharedWeights + async draft_launch/finish runtime failures:\n" +
                         "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        base_r1 = audit_r1_static(self.hpp, self.hip)
        self.assertEqual(base_r1, [], f"R5 requires R1 baseline clean first: {base_r1[:3]}")
        base_r4_full = run_r4_mock_runtime(
            self.hpp, self.hip, tag="x39_r5_base_r4_full",
            scenarios=(("full_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_G32": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),),
        )
        self.assertEqual(base_r4_full, [], f"R5 requires R4 full_suite baseline clean before mutant audit: {base_r4_full}")

        Mutator = Callable[[str, str], Tuple[str, str]]
        mutants: List[Tuple[str, str, Mutator]] = [
            ("M01_ENV_DEFAULT_FALSE", "R2",
             lambda h, s: (h, _replace_in_function(s, ENV_FN, r"return\s+true\s*;", "return false;"))),
            ("M02_ENV_NO_ABORT_INVALID", "R2",
             lambda h, s: (h, _replace_in_function(s, ENV_FN, r"std::abort\s*\(\s*\)\s*;", "return false;"))),
            ("M03_FUSED_KERNEL_SHFL", "R1",
             lambda h, s: (h, _inject_at_fn_body_start(
                 s, "fast_df2_rms_norm_quant_u8_kernel",
                 "volatile float _m = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_m;"))),
            ("M04_FUSED_KERNEL_LOCAL_ARRAY", "R1",
             lambda h, s: (h, _inject_at_fn_body_start(
                 s, "fast_df2_swiglu_quant_u8_kernel", "float4 tmp_arr[6]; (void)tmp_arr;"))),
            ("M05_FUSED_KERNEL_ATOMIC", "R1",
             lambda h, s: (h, _inject_at_fn_body_start(
                 s, "fast_df2_conv_prepare_quant_u8_kernel", "atomicAdd(x_sums, 1u);"))),
            ("M06_ZERO_ROW_BAD_XSUMS", "R3",
             lambda h, s: (h, _corrupt_zero_row_xsums(s))),
            ("M07_CONV_B0_GUARD_BROKEN", "R3",
             lambda h, s: (h, _corrupt_conv_b0_guard(s))),
            ("M08_SWIGLU_WRONG_SIGN", "R3",
             lambda h, s: (h, _corrupt_swiglu_sign(s))),
            ("M09_MISSING_BARRIER_SMEM_POISON", "R3",
             lambda h, s: (h, _drop_first_syncthreads(s, "fast_df2_rms_norm_quant_u8_kernel"))),
            ("M10_DRAFT_LAUNCH_SYNCS_STREAM", "R1",
             lambda h, s: (h, _inject_at_fn_body_start(
                 s, "draft_launch", "(void)cudaStreamSynchronize(nullptr);"))),
            ("M11_DROP_SHARED_PTR_DESIGN", "R1",
             lambda h, s: (h, re.sub(r"\bstd::shared_ptr\s*<\s*(?:[A-Za-z_]\w*::)*SharedWeights\s*>", "SharedWeights*", s))),
            ("M12_MASTER_DESTROY_FREES_SHARED_EARLY", "R4",
             lambda h, s: (h, _corrupt_master_early_free_shared(s))),
            ("M13_SFU_REGRESSED_RAW_RSQRTF", "R1",
             lambda h, s: (h, _replace_in_function(
                 s, "fast_df2_rms_norm_quant_u8_kernel",
                 r"(?:(?:herd::)?musa_math::rsqrtf_fast|fast_df2_rsqrtf)\s*\(", "rsqrtf("))),
            ("M14_NON_MUSA_ELSE_STUB_MISSING", "R1",
             lambda h, s: (_corrupt_non_musa_else_stub(h), s)),
            ("M15_DRAFT_LAUNCH_NO_INFLIGHT_FLAG", "R4",
             lambda h, s: (h, _replace_in_function(
                 s, "draft_launch", r"\bim\.draft_inflight\s*=\s*true\s*;", "/* MUTANT_NO_INFLIGHT */"))),
            ("M16_RMS_GAMMA_ZERO_USE_TOTSS", "R3",
             lambda h, s: (h, _corrupt_rms_nz_use_totss(s))),
            ("M17_CLONE_ALIASES_MASTER_SLOT_XN", "R4",
             lambda h, s: (h, _corrupt_clone_alias_slot_xn(s))),
        ]

        survived: List[str] = []
        for mname, kind, mut_fn in mutants:
            mh, ms = mut_fn(self.hpp, self.hip)
            if kind == "R1":
                errs = audit_r1_static(mh, ms, check_non_musa_compile=(mname == "M14_NON_MUSA_ELSE_STUB_MISSING"))
            elif kind == "R2":
                errs = run_r2_env_cct(ms, tag=f"x39_mut_{mname}")
            elif kind == "R3":
                errs = run_r3_fiber_oracle(ms, tag=f"x39_mut_{mname}")
            elif kind == "R4":
                errs = run_r4_mock_runtime(
                    mh, ms, tag=f"x39_mut_{mname}",
                    scenarios=(("full_suite", {ENV_NAME: "1", "HERD_MUSA_FAST_DF2_U4": "0", "HERD_MUSA_FAST_DF2_PROF": "0"}),),
                )
            else:
                raise ValueError(kind)
            if not errs:
                survived.append(f"{mname} ({kind})")

        self.assertEqual(survived, [], f"R5 mutants SURVIVED (must be 0): {survived}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
